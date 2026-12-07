#!/usr/bin/env bash
set -euo pipefail
cd "$(realpath "$(dirname "$0")/..")"

case "${1:-control}" in
    both) arms=(control "${HEADING_CANDIDATE:-balanced}") ;;
    control|balanced|auxiliary) arms=("${1:-control}") ;;
    *) echo "Usage: $0 [both|control|balanced|auxiliary]" >&2; exit 2 ;;
esac
if [[ "${RESUME:-0}" == 1 && ${#arms[@]} != 1 ]]; then
    echo 'Choose control or balanced when resuming' >&2
    exit 2
fi
resume="${RESUME:-0}"
batch="${BATCH_SIZE:-3}"
if [[ ! "$batch" =~ ^[1-9][0-9]*$ ]] || (( batch < 3 )); then
    echo 'Set BATCH_SIZE to at least 3 per GPU for a global batch of at least 6' >&2
    exit 2
fi

assets="$PWD/work_dirs/near24_polarity_retrain"
reference="$PWD/work_dirs/near24_camera_teacher/control"
revision="$PWD/work_dirs/near24_lidar_heading/revised"
output="${HEADING_OUTPUT:-$PWD/work_dirs/near24_fresh_heading}"
recovery="${HEADING_RECOVERY_REFERENCE:-}"
if [[ "${1:-}" == auxiliary && -z "$recovery" ]]; then
    echo 'Use scripts/launch_near24_heading_recovery.sh for the auxiliary arm' >&2
    exit 2
fi
weights="$PWD/weights/edgeai_yolox_tiny_encoder_neck.pt"
if [[ ! -s "$weights" ]]; then
    weights="$PWD/../raybev_yolox/weights/edgeai_yolox_tiny_encoder_neck.pt"
fi
export BACKBONE_WEIGHTS="${BACKBONE_WEIGHTS:-$weights}"
export SOURCE_CALIBRATION="$reference/source_calibration.json"
export CANONICAL_CALIBRATION="$reference/canonical_calibration.json"
export TRAIN_ANN="$revision/fisheye3dod_infos_train.pkl"
export VAL_ANN="$PWD/work_dirs/near24_annotations/fisheye3dod_infos_val.pkl"
export BACKBONE=yolox_tiny RESOLUTION=0.20 INIT_CHECKPOINT= RANDOM_INIT=0
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" NPROC_PER_NODE=2 BATCH_SIZE="$batch"
export AMP=1 EPOCHS="${EPOCHS:-20}" LR="${LR:-0.0003}" WORKERS="${WORKERS:-3}" SEED="${SEED:-3407}"
export ROTATION_PROBABILITY="${ROTATION_PROBABILITY:-0.5}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

common=(--fresh-heading-baseline "$assets/baseline.json"
        --camera-front-board-result "$assets/camera_heading_preflight/native_board_result"
        --annotation-revision "$revision/revision.json"
        --feature-jitter-pixels 0 --camera-dropout 0 --progress always)
if [[ -n "$recovery" ]]; then
    export INIT_CHECKPOINT="$output/seed/epoch20.pt"
    common+=(--heading-recovery-reference "$recovery" --encoder-lr-mult .1)
fi
if [[ "${DRY_RUN:-0}" != 1 ]]; then
    for arm in "${arms[@]}"; do
        if [[ "$resume" == 1 ]]; then
            test -s "$output/$arm/last.pt" || { echo "Missing $output/$arm/last.pt" >&2; exit 1; }
        elif [[ -e "$output/$arm" ]]; then
            echo "$output/$arm exists. Use RESUME=1 with that arm to continue." >&2
            exit 1
        fi
    done
    "${PYTHON:-python}" - <<'PY'
import torch

if not torch.cuda.is_available() or torch.cuda.device_count() < 2 or not torch.distributed.is_nccl_available():
    raise SystemExit('Two visible CUDA GPUs and a PyTorch build with NCCL are required.')
print('Training on ' + ', '.join(torch.cuda.get_device_name(i) for i in range(2)), flush=True)
PY
    mkdir -p "$output"
fi

for arm in "${arms[@]}"; do
    export OUT="$output/$arm" RESUME=
    if [[ "$resume" == 1 ]]; then
        export RESUME="$OUT/last.pt"
    fi
    extra=()
    if [[ "$arm" == balanced || "$arm" == auxiliary ]]; then
        extra+=(--fresh-heading-targets "$assets/targets_with_views.json")
        if [[ -n "${HEADING_MINED_TARGETS:-}" ]]; then
            extra+=(--mined-heading-targets "$HEADING_MINED_TARGETS")
        fi
    fi
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        bash scripts/launch_near24.sh "${common[@]}" "${extra[@]}"
    else
        bash scripts/launch_near24.sh "${common[@]}" "${extra[@]}" 2>&1 | tee -a "$output/$arm.log"
    fi
done
