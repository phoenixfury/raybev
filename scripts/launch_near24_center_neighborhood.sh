#!/usr/bin/env bash
set -euo pipefail

project="$(cd "$(dirname "$0")/.." && pwd)"
workspace="$(cd "$project/../.." && pwd)"
work="$project/work_dirs"
seed="$work/near24_fresh_heading/control"
pinned="$work/near24_polarity_retrain"
extension="$work/near24_dec01_clip_finetune/inputs"
out="${1:?Pass a new run directory}"
shift

export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
exec conda run --no-capture-output -n openmmlab python -u "$project/scripts/train_near24.py" \
  --root "$workspace/data/Custom/combined_bags_camera_ray_dedup_v2" \
  --train-ann "$extension/fisheye3dod_infos_train.pkl" \
  --val-ann "$work/near24_annotations/fisheye3dod_infos_val.pkl" \
  --source-calibration "$seed/source_calibration.json" \
  --canonical-calibration "$seed/canonical_calibration.json" \
  --init-checkpoint "$seed/last.pt" --out "$out" \
  --fresh-heading-baseline "$pinned/baseline.json" \
  --camera-front-board-result "$pinned/camera_heading_preflight/native_board_result" \
  --annotation-revision "$work/near24_lidar_heading/revised/revision.json" \
  --heading-recovery-reference "$work/near24_hard_heading/seed/reference.json" \
  --train-extension "$extension/training_extension.json" \
  --backbone yolox_tiny --resolution .20 --epochs 3 --batch-size 1 --workers 2 \
  --lr .00005 --encoder-lr-mult .1 --rotation-probability .5 \
  --feature-jitter-pixels 0 --camera-dropout 0 --amp --progress off \
  --center-neighborhood --terminal-only "$@"
