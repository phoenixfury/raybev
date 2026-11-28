#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(realpath "$(dirname "$0")/..")"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
BACKBONE="${BACKBONE:-yolox_tiny}"
RESOLUTION="${RESOLUTION:-0.20}"
DATA_ROOT="$PROJECT_DIR/../../data/Custom/combined_bags_camera_ray_dedup_v2"
if [[ -d "$PROJECT_DIR/../../data/combined_bags_camera_ray_dedup_v2" ]]; then
  DATA_ROOT="$PROJECT_DIR/../../data/combined_bags_camera_ray_dedup_v2"
fi
PREPARED="$PROJECT_DIR/work_dirs/near24_annotations"
if [[ -f "$PREPARED/fisheye3dod_infos_train.pkl" && -f "$PREPARED/fisheye3dod_infos_val.pkl" ]]; then
  DEFAULT_REVIEW="$PREPARED"
else
  DEFAULT_REVIEW="$PROJECT_DIR/datasets/combined_bags_camera_ray_manual_review_v7"
fi
REVIEW_DIR="$(realpath -m -- "${REVIEW_DIR:-$DEFAULT_REVIEW}")"
case "$BACKBONE" in
  yolox_tiny)
    DEFAULT_WEIGHTS="$PROJECT_DIR/weights/edgeai_yolox_tiny_encoder_neck.pt"
    if [[ ! -f "$DEFAULT_WEIGHTS" && -f "$PROJECT_DIR/../raybev_yolox/weights/edgeai_yolox_tiny_encoder_neck.pt" ]]; then
      DEFAULT_WEIGHTS="$PROJECT_DIR/../raybev_yolox/weights/edgeai_yolox_tiny_encoder_neck.pt"
    fi ;;
  yolo26s) DEFAULT_WEIGHTS="$PROJECT_DIR/weights/yolo26s.pt" ;;
  resnet18) DEFAULT_WEIGHTS="$PROJECT_DIR/weights/resnet18-f37072fd.pth" ;;
  *) echo "Unknown near24 BACKBONE=$BACKBONE" >&2; exit 1 ;;
esac
if [[ -n "${RESUME:-}" ]]; then
  INIT=(--resume "$RESUME")
elif [[ -n "${INIT_CHECKPOINT:-}" ]]; then
  INIT=(--init-checkpoint "$INIT_CHECKPOINT")
elif [[ "${RANDOM_INIT:-0}" == 1 ]]; then
  INIT=(--random-init)
else
  INIT=(--backbone-weights "${BACKBONE_WEIGHTS:-$DEFAULT_WEIGHTS}")
fi
COMMAND=("${PYTHON:-python}")
if [[ "${NPROC_PER_NODE:-2}" != 1 ]]; then
  COMMAND+=(-m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-2}")
fi
COMMAND+=(scripts/train_near24.py
  --backbone "$BACKBONE" --resolution "$RESOLUTION" "${INIT[@]}"
  --root "${ROOT:-$DATA_ROOT}"
  --train-ann "${TRAIN_ANN:-$REVIEW_DIR/fisheye3dod_infos_train.pkl}"
  --val-ann "${VAL_ANN:-$REVIEW_DIR/fisheye3dod_infos_val.pkl}"
  --source-calibration "${SOURCE_CALIBRATION:-$PROJECT_DIR/configs/calibration_baselink.json}"
  --canonical-calibration "${CANONICAL_CALIBRATION:-$PROJECT_DIR/configs/canonical_fisheye_800x640.json}"
  --out "${OUT:-$PROJECT_DIR/work_dirs/near24_${BACKBONE}_${RESOLUTION}m}"
  --batch-size "${BATCH_SIZE:-2}" --epochs "${EPOCHS:-20}" --workers "${WORKERS:-4}"
  --lr "${LR:-0.0002}" --rotation-probability "${ROTATION_PROBABILITY:-0.5}"
  --seed "${SEED:-3407}")
if [[ "${AMP:-1}" == 1 ]]; then COMMAND+=(--amp); fi
COMMAND+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${COMMAND[@]}"
  printf '\n'
else
  exec "${COMMAND[@]}"
fi
