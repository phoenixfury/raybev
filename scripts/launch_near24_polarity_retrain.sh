#!/usr/bin/env bash
set -euo pipefail
cd "$(realpath "$(dirname "$0")/..")"

assets="${POLARITY_ASSETS:-$PWD/work_dirs/near24_polarity_retrain}"
reference="${POLARITY_REFERENCE:-$PWD/work_dirs/near24_camera_teacher/control/best_reliable.pt}"
revision="$PWD/work_dirs/near24_lidar_heading/revised"
export INIT_CHECKPOINT="$reference"
export SOURCE_CALIBRATION="${SOURCE_CALIBRATION:-$(dirname "$reference")/source_calibration.json}"
export CANONICAL_CALIBRATION="${CANONICAL_CALIBRATION:-$(dirname "$reference")/canonical_calibration.json}"
export TRAIN_ANN="${TRAIN_ANN:-$revision/fisheye3dod_infos_train.pkl}"
export VAL_ANN="${VAL_ANN:-$PWD/work_dirs/near24_annotations/fisheye3dod_infos_val.pkl}"
export OUT="${OUT:-$assets/protected}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-1}" BATCH_SIZE="${BATCH_SIZE:-2}" EPOCHS="${EPOCHS:-3}"
export LR="${LR:-0.0002}" BACKBONE=yolox_tiny RESOLUTION=0.20 ROTATION_PROBABILITY=0

exec bash scripts/launch_near24.sh \
    --annotation-revision "${ANNOTATION_REVISION:-$revision/revision.json}" \
    --polarity-reference "$reference" --polarity-targets "$assets/targets_with_views.json" --polarity-camera-cues \
    --polarity-baseline "$assets/baseline.json" --encoder-lr-mult .15 \
    --feature-jitter-pixels 0 --camera-dropout 0 --progress always "$@"
