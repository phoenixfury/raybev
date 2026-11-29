#!/usr/bin/env bash
set -euo pipefail
cd "$(realpath "$(dirname "$0")/..")"

case "${1:-}" in
    control|reviewed|diverse|all) ARM="$1"; shift ;;
    *) echo 'Usage: bash scripts/launch_near24_lidar_heading.sh {control|reviewed|diverse|all}' >&2; exit 2 ;;
esac

EXPERIMENT="$(realpath -m -- "${EXPERIMENT:-work_dirs/near24_lidar_heading}")"
SOURCE_LABELS="$(realpath -m -- "${SOURCE_LABELS:-work_dirs/near24_annotations}")"
export INIT_CHECKPOINT="${INIT_CHECKPOINT:-$PWD/work_dirs/near24_control_continue/best_reliable.pt}"
export SOURCE_CALIBRATION="${SOURCE_CALIBRATION:-$PWD/work_dirs/near24_control_continue/source_calibration.json}"
export CANONICAL_CALIBRATION="${CANONICAL_CALIBRATION:-$PWD/work_dirs/near24_control_continue/canonical_calibration.json}"
export BACKBONE=yolox_tiny RESOLUTION=0.20
export EPOCHS="${EPOCHS:-6}" BATCH_SIZE="${BATCH_SIZE:-8}" LR="${LR:-0.00002}" SEED="${SEED:-3407}"
export VAL_ANN="$SOURCE_LABELS/fisheye3dod_infos_val.pkl"
expected=26c5645c41893aecd89a255a71d25915c593529eced3c0fa8bb1744db9c706f3

if [[ -z "${RESUME:-}" ]]; then
    actual="$(sha256sum -- "$INIT_CHECKPOINT")"
    if [[ "${actual%% *}" != "$expected" ]]; then
        echo 'Use the pinned epoch-14 checkpoint from near24_control_continue.' >&2
        exit 1
    fi
fi

launch_arm() (
    local arm="$1"
    shift
    export OUT="${OUT:-$EXPERIMENT/$arm}"
    export TRAIN_ANN="$SOURCE_LABELS/fisheye3dod_infos_train.pkl"
    extra=()
    if [[ "$arm" != control ]]; then
        export TRAIN_ANN="$EXPERIMENT/revised/fisheye3dod_infos_train.pkl"
        local revision="$EXPERIMENT/revised/revision.json"
        if [[ ! -f "$TRAIN_ANN" || ! -f "$revision" ]]; then
            echo "Missing prepared TRAIN revision under $EXPERIMENT/revised" >&2
            exit 1
        fi
        extra+=(--annotation-revision "$revision")
    fi
    if [[ "$arm" == diverse ]]; then
        extra+=(--diverse-heavy-sampling)
    fi
    bash scripts/launch_near24.sh "${extra[@]}" "$@"
)

if [[ "$ARM" == all ]]; then
    if [[ -n "${OUT:-}${RESUME:-}" ]]; then
        echo 'Use OUT or RESUME with a specific experiment arm.' >&2
        exit 1
    fi
    for arm in control reviewed diverse; do
        if [[ "${DRY_RUN:-0}" != 1 && -e "$EXPERIMENT/$arm" ]]; then
            echo "Run directory already exists: $EXPERIMENT/$arm. Select the next arm directly." >&2
            exit 1
        fi
    done
    if [[ ! -f "$EXPERIMENT/revised/fisheye3dod_infos_train.pkl" || ! -f "$EXPERIMENT/revised/revision.json" ]]; then
        echo "Missing prepared TRAIN revision under $EXPERIMENT/revised" >&2
        exit 1
    fi
    for arm in control reviewed diverse; do
        launch_arm "$arm" "$@"
    done
else
    launch_arm "$ARM" "$@"
fi
