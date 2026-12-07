#!/usr/bin/env bash
set -euo pipefail

project="$(cd "$(dirname "$0")/.." && pwd)"
dataset="$(realpath -m "${1:?Pass the KITTI-360 data directory}")"
output="$(realpath -m "${2:?Pass a new RayBEV run directory}")"
python="${PYTHON:-python}"
batch="${BATCH_PER_GPU:-8}"
epochs="${EPOCHS:-20}"
if [[ ! "$batch" =~ ^[1-9][0-9]*$ || ! "$epochs" =~ ^[1-9][0-9]*$ ]] || ((batch < 8 || epochs < 6)); then
    echo "Require BATCH_PER_GPU >= 8 and EPOCHS >= 6" >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
init=(--random-init)
repair=()
learning_rate="${LR:-0.0002}"
if [[ "${KITTI_HEAVY_REPAIR:-0}" == 1 ]]; then
    repair=(--kitti360-heavy-repair)
    learning_rate="${LR:-0.00005}"
fi
if [[ "${RESUME:-0}" == 1 ]]; then
    test -s "$output/last.pt"
    init=(--resume "$output/last.pt")
elif [[ -e "$output" ]]; then
    echo "Choose a new output directory or set RESUME=1" >&2
    exit 2
fi
if [[ -n "${INITIAL_CHECKPOINT:-}" ]]; then
    if [[ "${KITTI_HEAVY_REPAIR:-0}" != 1 || "${RESUME:-0}" == 1 ]]; then
        echo "INITIAL_CHECKPOINT requires KITTI_HEAVY_REPAIR=1 and a fresh output directory" >&2
        exit 2
    fi
    checkpoint="$(realpath "$INITIAL_CHECKPOINT")"
    test -s "$checkpoint"
    init=(--init-checkpoint "$checkpoint")
fi
"$python" -c 'import torch, torchvision, yaml, cv2; assert torch.cuda.device_count() == 2, "Expose two CUDA GPUs"'
command -v curl >/dev/null
prepared="$dataset/raybev_near24"
if [[ "${KITTI_HEAVY_REPAIR:-0}" == 1 ]]; then
    prepared="$output.prepared"
fi
if [[ "${RESUME:-0}" != 1 ]]; then
    download=()
    if [[ -n "${KITTI_DRIVES:-}" ]]; then
        read -r -a drives <<< "$KITTI_DRIVES"
        download+=(--drives "${drives[@]}")
    fi
    if [[ "${SKIP_DOWNLOAD:-0}" == 1 ]]; then
        download+=(--skip-download)
    fi
    "$python" -u "$project/scripts/prepare_kitti360_near24.py" --root "$dataset" --prepared-dir "$prepared" \
        --stride "${FRAME_STRIDE:-5}" --ground-offset "${GROUND_OFFSET:-0.8}" \
        --val-drive "${VAL_DRIVE:-7}" --calibration-drive "${CALIBRATION_DRIVE:-9}" "${download[@]}"
fi
"$python" -u -m torch.distributed.run --standalone --nproc_per_node=2 "$project/scripts/train_near24.py" \
    --root "$dataset" --train-ann "$prepared/train.pkl" --val-ann "$prepared/val.pkl" \
    --source-calibration "$prepared/calibration.json" --canonical-calibration "$prepared/calibration.json" \
    --out "$output" "${init[@]}" --kitti360 "${repair[@]}" --center-neighborhood --heavy-proposal-head \
    --heavy-region-route --heavy-route-v2 --heavy-center-refinement --heavy-joint-readout --heavy-center-guard \
    --batch-size "$batch" --epochs "$epochs" --workers "${WORKERS_PER_GPU:-4}" --lr "$learning_rate" \
    --encoder-lr-mult 1 --camera-dropout 0 --feature-jitter-pixels 0 --rotation-probability 0 \
    --amp --terminal-only --progress off
