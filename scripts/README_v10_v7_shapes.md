# V7 shape-hypothesis experiment

Fresh experiment: `raybev_v10_medium_v7_shapes`. Reference:
`raybev_v10_medium_v7_control`, best epoch 18 (29.695% mAP).

## Server installation

Transfer `release_bundles/raybev_v10_medium_v7_shapes.tar.gz` to the server.
Extract **inside the server RayBEV project directory**, e.g.
`~/mmdetection3d/projects/raybev`, not the repository root. Back up your server
code or commit it before extraction: the bundle updates the training code.
It does not contain/overwrite dataset annotations or trained checkpoints.

```bash
cd ~/mmdetection3d/projects/raybev
tar -xzf /path/to/raybev_v10_medium_v7_shapes.tar.gz
sha256sum -c SHA256SUMS_v10_v7_shapes.txt
```

Use the same Python/Conda environment as the completed control. Existing server
requirements: full V7 annotation directory including review/track-ID metadata,
unchanged calibration, image dataset, and the same COCO `yolo26m.pt`.
The bundle contains the frozen V7 `input_contract.json` and other preparation
assets; no separate data preparation or anchor fitting command is needed.
Training itself refits TRAIN anchors as in the control.

Your previous server run used `../../data/combined_bags_camera_ray_dedup_v2`,
without the laptop's `Custom/` component:

```bash
export ROOT="$(realpath ../../data/combined_bags_camera_ray_dedup_v2)"
DRY_RUN=1 bash scripts/launch_v10_v7_shapes.sh
bash scripts/launch_v10_v7_shapes.sh
```

If weights are elsewhere, set `YOLO26_WEIGHTS=/path/to/yolo26m.pt` before both
commands. Its hash must match the control's COCO initialization. `PYTHON` may
select the environment's Python; `torchrun` must belong to that same environment.
Defaults: batch **4/GPU**, accumulation **2**, **2 GPUs**, effective batch **16**,
64 epochs, LR 0.0002, seed 3407. Changing these invalidates this controlled pair
and is rejected. `WORKERS` may be adjusted if necessary. No CUDA memory increase
is expected from more network parameters: tensor counts/points/stages are
unchanged, but this has not been GPU/DDP memory-tested locally.

Output: `work_dirs/raybev_v10_medium_v7_shapes`. Existing checkpoint/history
files cause refusal, not overwrite or automatic resume. For a clean repeat,
set a NEW `OUT`; do not point it at the control. No extra CLI training arguments
are accepted, so other V10 fixes cannot accidentally enter this ablation.

## What changes

Only `--shape-balanced-anchors --shape-balanced-proposals` are added. Sizes
come from TRAIN geometry, never a GT/predicted class lookup. Length bins:
<2.5, 2.5–5.5, 5.5–8.5, 8.5–14, >=14 m. Budgets: 8/60/12/12/8%.
XY locations and yaw stay identical; Z follows `ground_z + height/2`.
The existing spatial fitting itself retains its class-count weighting in both
arms; only the size-hypothesis selection is class-independent.

| Initial bank | Control | Shapes |
| --- | --- | --- |
| 161 learned sizes by length bin | 10,141,8,2,0 | 13,97,19,19,13 |
| 64 proposal sizes by length bin | 6,55,3,0,0 | 5,38,8,8,5 |

Static learned-anchor Car VAL coverage within 2 m remains **5,025/8,632 (58.21%)**.
This is not learned+image-proposal coverage, a localization guarantee, or an
estimate of the new run's final detection recall.

Unchanged: medium backbone/COCO initialization, random 3D heads, Q225/C96/four
stages, 13 support points, losses, sampler, augmentations, matching, NMS, V7
data, seed and schedule. No ROSA teacher, control warm start, logit boost,
foreground-balancing/context changes or endpoint supervision.

## What to compare

Keep full history and all checkpoint metrics, not only `last.pt`.

- Truck supported raw XY coverage versus correct semantics given coverage at
  each stage; control epoch 18 has 108/115 geometry-covered, but only 30/108
  Truck classifications under the independent one-to-one diagnostic.
- Truck LWH ratios and AP at 0.5/1/2/4 m. Control's best-geometry median LWH
  ratio is 0.668/0.755/0.718; strict Truck AP at 0.5 and 1 m is zero.
- Car coverage/AP and FP/frame at fixed 50% and 75% recall. Reference epoch-18
  FP/frame: 0.228 and 3.347; epoch-64: 0.182 and 2.807. Compare matched epochs
  and best checkpoints without hiding class-specific regressions.
- Unseen-ID Van recall: 6/33 at control epoch 18, not the aggregate Van score.
- Bus per track and tram separately: control detects 12/16 on one tram but
  0/7 across the other Bus-labeled tracks at score >=0.1.

No improvement is assumed. Better size coverage without better unseen-heavy
classification would support the next separate context/semantic-objective
experiments. See `analysis/v10_v7_shapes/ROSA_vs_RayBEV.md` for the architecture
comparison and `analysis/v10_v7_shapes/experiment.json` for the frozen recipe.
