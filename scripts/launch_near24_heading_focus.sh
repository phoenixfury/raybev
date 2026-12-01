#!/usr/bin/env bash
set -euo pipefail
cd "$(realpath "$(dirname "$0")/..")"
case "${1:-}" in
  control) facing=0 weather=0 ;;
  facing) facing=1 weather=0 ;;
  weather) facing=1 weather=0.40 ;;
  *) echo 'Usage: bash scripts/launch_near24_heading_focus.sh {control|facing|weather}' >&2; exit 2 ;;
esac

arm="$1"
shift
seed_run="$PWD/work_dirs/near24_center_views/control"
data="$PWD/work_dirs/near24_lidar_heading/revised"
manifest="${HEADING_EVIDENCE:-$PWD/work_dirs/near24_heading_focus/eligible.json}"
export INIT_CHECKPOINT="${INIT_CHECKPOINT:-$seed_run/best_reliable.pt}"
export SOURCE_CALIBRATION="${SOURCE_CALIBRATION:-$seed_run/source_calibration.json}"
export CANONICAL_CALIBRATION="${CANONICAL_CALIBRATION:-$seed_run/canonical_calibration.json}"
export TRAIN_ANN="${TRAIN_ANN:-$data/fisheye3dod_infos_train.pkl}"
export VAL_ANN="${VAL_ANN:-$PWD/work_dirs/near24_annotations/fisheye3dod_infos_val.pkl}"
export OUT="${OUT:-$PWD/work_dirs/near24_heading_focus/$arm}"
export EPOCHS="${EPOCHS:-6}" LR="${LR:-0.00005}" BATCH_SIZE="${BATCH_SIZE:-8}" SEED="${SEED:-3407}"
export BACKBONE=yolox_tiny RESOLUTION=0.20
if [[ -z "${RESUME:-}" ]]; then
    actual="$(sha256sum -- "$INIT_CHECKPOINT")"
    case "${actual%% *}" in
        a214b27abadd407d15ca141c8c17d5a97ecbd280bf0042de86035bf8fb3fac7c|f08d9efc4cc6053f314308935372d7097bfe5e44782236a30e3362c1dd6a58a0) ;;
        *)
        echo 'Use the selected center-views or heading fine-tune control checkpoint.' >&2
        exit 1 ;;
    esac
fi
exec bash scripts/launch_near24.sh "$@" --annotation-revision "${ANNOTATION_REVISION:-$data/revision.json}" \
    --diverse-heavy-sampling --heading-evidence "$manifest" --verified-facing-weight "$facing" \
    --side-corruption-probability "$weather"
