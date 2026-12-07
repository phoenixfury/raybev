#!/usr/bin/env bash
set -euo pipefail

project="$(cd "$(dirname "$0")/.." && pwd)"
native="$(realpath "${1:?Pass the native combined dataset root}")"
kitti="$(realpath "${2:?Pass the KITTI-360 root}")"
prepared="$(realpath "${3:?Pass the prepared KITTI directory containing train.pkl and calibration.json}")"
checkpoint="$(realpath "${4:?Pass the native RayBEV best_heavy.pt}")"
validation="$(realpath "${5:?Pass the original RayBEV validation PKL}")"
out="$(realpath -m "${6:?Pass a new output directory}")"
shift 6

python="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
"$python" -c 'import torch; assert torch.cuda.device_count() == 2, "Expose two CUDA GPUs"'
exec "$python" -u -m torch.distributed.run --standalone --nproc_per_node=2 \
    "$project/scripts/train_native_kitti_mixed.py" --native-root "$native" \
    --native-val "$validation" --seed-checkpoint "$checkpoint" \
    --native-source "$(dirname "$checkpoint")/source_calibration.json" \
    --native-canonical "$(dirname "$checkpoint")/canonical_calibration.json" \
    --kitti-root "$kitti" --kitti-prepared "$prepared" --out "$out" \
    --epochs "${EPOCHS:-6}" --batch-size "${BATCH_PER_GPU:-8}" \
    --workers "${WORKERS_PER_GPU:-4}" --lr "${LR:-0.00005}" \
    --kitti-weight "${KITTI_WEIGHT:-0.25}" "$@"
