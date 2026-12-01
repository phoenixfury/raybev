#!/usr/bin/env bash
set -euo pipefail
cd "$(realpath "$(dirname "$0")/..")"
arm="${1:?Specify control or joint}"
shift
case "$arm" in
  control) recipe=control ;;
  joint) recipe=weather ;;
  *) exit 2 ;;
esac
export OUT="${OUT:-work_dirs/near24_late_bev/$arm}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-1}" BATCH_SIZE="${BATCH_SIZE:-2}" EPOCHS="${EPOCHS:-1}"
exec bash scripts/launch_near24_heading_focus.sh "$recipe" --late-bev "$@"
