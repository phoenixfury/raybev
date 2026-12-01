#!/usr/bin/env bash
set -euo pipefail
cd "$(realpath "$(dirname "$0")/..")"
arm="${1:?Specify candidate or control}"
shift
case "$arm" in
  candidate) recipe=facing ;;
  control) recipe=control ;;
  *) echo 'Specify candidate or control' >&2; exit 2 ;;
esac
export OUT="${OUT:-work_dirs/near24_heading_finetune/$arm}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-1}" BATCH_SIZE="${BATCH_SIZE:-2}" EPOCHS="${EPOCHS:-3}"
exec bash scripts/launch_near24_heading_focus.sh "$recipe" --heading-finetune --progress always "$@"
