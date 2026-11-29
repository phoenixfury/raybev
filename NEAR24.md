# RayBEV Lite within 24 m

The four 800×640 canonical camera views share a stride-8 image encoder and lift
to three height planes at 0.4, 1.4, and 2.8 m. The default BEV is 240×240 at
0.20 m in the ±24 m BASELINK square. The reference 192×192 run uses 0.25 m
cells. Training and decoding use the 24 m center radius. The lift and all
learned layers stay in one TIDL partition. Native camera warping, box decoding,
heading sign selection, and rotated NMS run outside it.

The class/objectness, geometry/quality, and heading stems operate at full BEV
resolution. XY offsets are continuous and their loss is measured in meters.
The heading outputs predict doubled-angle axis and signed facing separately.
The decoded tenth column is a heading confidence score that accounts for both
axis magnitude and facing margin. Reports measure its coverage and flip rate
against labels. It is a confidence score rather than a calibrated probability.

## Prepare the server data

Use the reviewed V7 annotations and their original native camera images.
`ROOT` points to the image root, even when annotations are stored separately.
The prepared files preserve frame and track IDs, native pose, and CLIDAR
coordinates. Radius membership is computed using the CLIDAR-to-BASELINK
transform. Training retains footprint-overlap boxes beyond 24 m as ignored
background regions. Evaluation retains every labeled center inside 24 m and
reports boundary footprints separately.

```bash
cd projects/raybev_lite
SOURCE=datasets/combined_bags_camera_ray_manual_review_v7
LABELS=work_dirs/near24_annotations
python scripts/prepare_near24_annotations.py \
  --train-ann "$SOURCE/fisheye3dod_infos_train.pkl" \
  --val-ann "$SOURCE/fisheye3dod_infos_val.pkl" \
  --source-calibration configs/calibration_baselink.json \
  --output "$LABELS"
```

The prepared data contain 86,967 TRAIN centers across 9,959 frames and 7,654
VAL centers across 1,034 frames. The validation set has 2 cyclists and 22 buses.
The boundary report includes 214 VAL boxes whose footprints intersect 24 m
and whose centers are outside the BEV square.

## Backbone audit

These encoder counts include the C32 stride-8 feature adapter. MACs count
convolutions for one 800×640 camera image. The four views share all parameters.
The SDK checks used exact 20 cm topologies and one calibration frame.

| Encoder | Parameters | MACs per view | SDK 9.1 evidence |
| --- | ---: | ---: | --- |
| EdgeAI YOLOX-Tiny | 2.72 M | 4.86 G | 696/696 nodes in one compiled graph, static audit passed, host TIDL executed |
| ResNet-18 | 11.23 M | 18.60 G | 412/412 nodes in one compiled graph, static audit passed |
| YOLO26-S | 4.51 M | 7.12 G | 712/712 nodes partitioned after an exact SPPF pooling rewrite. The native compiler returned no device dataflow for the probe. |

YOLO26-S has the strongest published object-detection pretraining of these
choices and is the first accuracy challenger for a matched 24 m experiment.
The published COCO and ImageNet results come from different full models and
tasks. The local ROSA classification ranking requires trained comparisons.
YOLOX-Tiny is the device-first training default. It is the most economical
encoder tested here, and its topology completed compilation and host inference.
ResNet-18 provides an ImageNet-pretrained control with substantially higher
image compute. The exact YOLO26-S pooling rewrite uses two 3×3 pools for each
5×5 SPPF pool. The rewrite recovered full partitioning, and the SDK device
artifact gate still failed on the tested topology.
[YOLO26 detection models](https://docs.ultralytics.com/tasks/detect) ·
[YOLOX model zoo](https://github.com/Megvii-BaseDetection/YOLOX/tree/main/demo/ONNXRuntime) ·
[TorchVision ResNet-18](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18)

## Train and compare

Use the existing PyTorch and TorchVision server environment. OpenCV is needed
when a source-to-canonical remap is required. YOLO26-S uses the optional
Ultralytics environment in `requirements-yolo26.txt`. Supply the trusted
unfused COCO `yolo26s.pt` checkpoint. YOLOX uses the EdgeAI encoder/neck
checkpoint from the existing project. ResNet-18 accepts the TorchVision
ImageNet-1K V1 state dictionary.
[YOLO26-S weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt) ·
[TorchVision ResNet-18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth)

```bash
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 BATCH_SIZE=2 \
  ROOT=/path/to/native/camera/dataset REVIEW_DIR="$LABELS" \
  BACKBONE=yolox_tiny BACKBONE_WEIGHTS=/path/to/edgeai_yolox_tiny_encoder_neck.pt \
  OUT=work_dirs/near24_yolox_020 bash scripts/launch_near24.sh
```

For the resolution control, set `RESOLUTION=0.25` and use a fresh `OUT`.
For the backbone comparisons, select `BACKBONE=resnet18` or
`BACKBONE=yolo26s` and the corresponding pretrained weights. Keep the split,
seed, batch size, and schedule matched. `NPROC_PER_NODE=1` runs without DDP.
`DRY_RUN=1` prints the resolved command. To resume a run, set
`RESUME=$OUT/last.pt` and reuse its schedule settings.

The launcher uses the prepared split by default when it exists at
`work_dirs/near24_annotations`. Validation is FP32 and reports macro AP at
0.25 and 0.5 m, geometry-matched class confusion, XY P90, per-class recall,
axis and directed heading errors, and joint detection, size, and heading
success. It reports 20–24 m and unseen track slices separately.
`best_reliable.pt` uses joint reliability followed by tight AP for ties.
Partial smoke runs write a separate `last.pt` marked as smoke.

## SDK 9.1 export and validation

```bash
python scripts/export_near24.py \
  --checkpoint work_dirs/near24_yolox_020/best_reliable.pt \
  --root /path/to/native/camera/dataset \
  --train-ann "$PWD/$LABELS/fisheye3dod_infos_train.pkl" \
  --val-ann "$PWD/$LABELS/fisheye3dod_infos_val.pkl" \
  --source-calibration configs/calibration_baselink.json \
  --canonical-calibration configs/canonical_fisheye_800x640.json \
  --calibration-frames 32 --holdout-frames 16 --output work_dirs/near24_export
```

The export also supports `--probe-backbone yolox_tiny` and
`--resolution 0.20` for a pretraining topology probe in place of
`--checkpoint`. Use the existing patched SDK 9.1 tools, TI ONNX Runtime 1.14
host environment, and host allocator library from the V4 setup. The SDK
compile defaults to INT8 Gathers with the twelve protected INT16 lift seeds.
Add `--promote-heading` for a measured shared-feature and heading-stem
precision ablation. Add `--promote-objectness` to test INT16 in the shared
output, classification stem, and objectness logits. Use the same calibration
frames and holdout for both compilations. The compiled schedule still needs
all static checks.

Use `--preserve-lift-projection-scale --sdk-rtos /path/to/sdk` for the packed
lift scale correction. The compiler verifies the twelve depthwise identity
projections in ONNX, then preserves each signed INT8 input range through its
projection. The static audit checks the input and output scales in the
compiled binary, including projections that widen to signed INT16.
`--replay-calibration /path/to/previous/compiled` reuses the
verified camera tensors of an identical export. The SDK recalibrates the new
network on those inputs.
Use `--promote-lift-accumulation` to test INT16 on the weighted products and
their reductions. Add `--promote-lift-weights` to preserve precision in the
interpolation weight maps and their expansions. Both options retain signed
INT8 Gather inputs.
With both options and the projection correction, use
`--preserve-lift-accumulation-range` to guard the products, sums, and final
concatenation against clipping. The range floors come from the normalized
interpolation coefficients and the signed input domains.
[SDK 9.1 setup and fixes](../raybev_yolox/README_TIDL_V4.md)

```bash
export SOC=AM69A RAYBEV_REMOVE_REDUNDANT_RESHAPE_COPY=1
export TIDL_RT_AVX_REF=1 RAYBEV_HOST_EXTMEM_L2=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TIDL_TOOLS_PATH=/path/to/patched/tidl_tools
export LD_LIBRARY_PATH="$TIDL_TOOLS_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD=/path/to/host_alloc_probe.so
SDK_PYTHON=/path/to/tidl91/python
SDK_RTOS=/path/to/ti-processor-sdk-rtos-j784s4-evm-09_01_00_06

"$SDK_PYTHON" scripts/tidl_near24.py compile \
  --export work_dirs/near24_export --output work_dirs/near24_compiled \
  --sdk-rtos "$SDK_RTOS" --preserve-lift-projection-scale \
  --promote-lift-accumulation --promote-lift-weights --preserve-lift-accumulation-range
"$SDK_PYTHON" scripts/tidl_near24.py compare --export work_dirs/near24_export \
  --compiled work_dirs/near24_compiled --output work_dirs/near24_paired
unset LD_PRELOAD

python scripts/audit_near24_tidl.py --compiled work_dirs/near24_compiled \
  --sdk-rtos "$SDK_RTOS" \
  --output work_dirs/near24_static.json
python scripts/score_near24_tidl.py --export work_dirs/near24_export \
  --compiled work_dirs/near24_compiled --paired work_dirs/near24_paired \
  --static-report work_dirs/near24_static.json --output work_dirs/near24_task.json
```

The compiler requires one partition containing every node. The audit checks
the Gather source precision, nonnegative fused Clip types, elementwise operand
layouts, copy dimensions, native data IDs, and device scratch. The task report
applies the established 2 AP point, 0.02 size-error, and 5° heading-error
quantization limits at 24 m to represented classes. Pass the pinned V4 export
directory with `--v4-export` to score its FP32 ONNX on the identical held-out
feeds.

Package the accepted artifact with `scripts/package_near24_board.py` using the
SDK 9.1 cross compiler, matching runtime libraries, and the static and host
reports. A topology probe needs explicit `--allow-probe` at compilation
and `--allow-untrained-probe` when packaging. After confirming a free C7x
core, run the package’s `run_tidl.sh` with `RAYBEV_CORE` set to that core and
a new absolute result path. The native runner checks SDK status and all eight
outputs and records per-frame timing. It measures the graph only.

## Follow a run

Open `metrics.html` in the run directory. Rank 0 refreshes the report during
training and after validation. It shows detection AP at 25 and 50 cm, joint
detection and pose F1, per-class recall and heading flips, throughput, and
phase times. The live status estimates the remaining run from batch speed and
observed validation time. The first estimate for the whole run appears during
the first validation pass. Forward or serve the run directory on your usual
server connection to view updates remotely.

For an existing run, render its saved metrics with
`python scripts/report_near24.py /path/to/run`. Runtime metrics are available
for runs that recorded phase time.

## Facing fine-tuning experiment

Both arms start from the pinned YOLOX-Tiny epoch-20 weights with a fresh
optimizer and cosine schedule. Defaults are six epochs, batch eight per GPU,
two GPUs and a starting head learning rate of 0.00005. The facing arm keeps
the existing front-vector regression and adds a weighted penalty when the
front vector points the wrong way or has a weak projection onto the predicted
axis. This penalty uses axes within 45° of the labeled axis and sends no
gradient through the axis used as its reference. The graph and decoder stay
the same. Validation uses the original loss in both arms.

```bash
CUDA_VISIBLE_DEVICES=0,1 ROOT=/path/to/native/camera/dataset bash scripts/launch_near24_facing.sh control
CUDA_VISIBLE_DEVICES=0,1 ROOT=/path/to/native/camera/dataset bash scripts/launch_near24_facing.sh facing
python scripts/compare_near24_facing.py work_dirs/near24_facing_control work_dirs/near24_facing_facing
```

Run the two commands sequentially if they share GPUs. Change batch size,
epoch count, seed, or learning rate identically in both arms. The launcher
accepts `DRY_RUN=1`, `INIT_CHECKPOINT`, `OUT`, and `RESUME`. The existing
training dashboard is produced in each output directory.

The comparison uses the same final epoch in both arms. Advance the facing
candidate to TIDL validation if car heading flips fall by at least two
percentage points, full-pose car hits increase at 20–24 m, and car recall at
50 cm and class-average joint F1 each fall by at most one percentage point.
Review the validation history alongside this comparison.

For annotation review, use `scripts/audit_heading_heavy_data.py` with
`--near24-annotations work_dirs/near24_annotations`. It records world-frame
heading discontinuity candidates with sequence, track and frame tokens.
These candidates can include identity switches and need visual review.

## How to directly build after training

```
cd /home/mostafa/mmdetection3d/projects/raybev_lite
set -euo pipefail

RUN="$PWD/work_dirs/near24_control_continue"
ROOT="$PWD/../../data/Custom/combined_bags_camera_ray_dedup_v2"
LABELS="$PWD/work_dirs/near24_annotations"
OUT="$RUN/tidl_$(date +%Y%m%d_%H%M%S)"

PY=/home/mostafa/.conda/envs/openmmlab/bin/python
SDK="$PWD/../raybev_yolox/exports"
SDK_PY="$SDK/tidl91_python310/bin/python"
BACKPORT="$SDK/ti_backport_sources"
SDK_RTOS="$BACKPORT/ti-processor-sdk-rtos-j784s4-evm-09_01_00_06"

# Export ONNX and prepare fresh calibration and holdout inputs.
"$PY" scripts/export_near24.py \
  --checkpoint "$RUN/best_reliable.pt" \
  --root "$ROOT" \
  --train-ann "$LABELS/fisheye3dod_infos_train.pkl" \
  --val-ann "$LABELS/fisheye3dod_infos_val.pkl" \
  --source-calibration "$RUN/source_calibration.json" \
  --canonical-calibration "$RUN/canonical_calibration.json" \
  --calibration-frames 16 --holdout-frames 24 \
  --output "$OUT/onnx"
```

# Use a separate SDK tools copy for this build

```
cp -a "$SDK/tidl91_host_nonnegative_clip_20261127/tidl_tools" "$OUT/"

(
  export SOC=AM69A TIDL_RT_AVX_REF=1 RAYBEV_HOST_EXTMEM_L2=1
  export RAYBEV_REMOVE_REDUNDANT_RESHAPE_COPY=1
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export TIDL_TOOLS_PATH="$OUT/tidl_tools"
  export LD_LIBRARY_PATH="$TIDL_TOOLS_PATH"
  export LD_PRELOAD="$BACKPORT/host_alloc_probe.so"

  "$SDK_PY" scripts/tidl_near24.py compile \
    --export "$OUT/onnx" --output "$OUT/compiled" \
    --sdk-rtos "$SDK_RTOS" \
    --preserve-lift-projection-scale \
    --promote-lift-accumulation --promote-lift-weights \
    --preserve-lift-accumulation-range

  env -u LD_PRELOAD -u LD_LIBRARY_PATH \
    "$PY" scripts/audit_near24_tidl.py \
    --compiled "$OUT/compiled" --sdk-rtos "$SDK_RTOS" \
    --output "$OUT/static.json"

  "$SDK_PY" scripts/tidl_near24.py compare \
    --export "$OUT/onnx" --compiled "$OUT/compiled" \
    --output "$OUT/paired"
)

"$PY" scripts/score_near24_tidl.py \
  --export "$OUT/onnx" --compiled "$OUT/compiled" \
  --paired "$OUT/paired" --static-report "$OUT/static.json" \
  --output "$OUT/host_accuracy.json"

jq '{host_preflight_pass, task_gates}' "$OUT/host_accuracy.json"
```
