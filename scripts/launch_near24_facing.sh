#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(realpath "$(dirname "$0")/..")"
cd "$PROJECT_DIR"
case "${1:-}" in
    control) MARGIN=0 ;;
    facing) MARGIN=0.25 ;;
    *) echo "Usage: bash scripts/launch_near24_facing.sh {control|facing}" >&2; exit 2 ;;
esac
ARM="$1"
shift
export BACKBONE=yolox_tiny RESOLUTION=0.20
export EPOCHS="${EPOCHS:-6}" BATCH_SIZE="${BATCH_SIZE:-8}" LR="${LR:-0.00005}"
export OUT="${OUT:-$PROJECT_DIR/work_dirs/near24_facing_$ARM}"
export REVIEW_DIR="${REVIEW_DIR:-$PROJECT_DIR/work_dirs/near24_annotations}"
export INIT_CHECKPOINT="${INIT_CHECKPOINT:-$PROJECT_DIR/work_dirs/near24_yolox_020_tiny/best_reliable.pt}"
EXPECTED=55456b5da83cca35f7f4212c7dd033e4289354e0ff7b062c512835e7d8ee0cde
if [[ -z "${RESUME:-}" ]]; then
    ACTUAL="$(sha256sum -- "$INIT_CHECKPOINT")"
    if [[ "${ACTUAL%% *}" != "$EXPECTED" ]]; then
        echo 'The experiment requires the pinned YOLOX-Tiny epoch-20 checkpoint.' >&2
        exit 1
    fi
fi
exec bash scripts/launch_near24.sh "$@" --facing-margin-weight "$MARGIN"
