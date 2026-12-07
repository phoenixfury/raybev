#!/usr/bin/env bash
set -euo pipefail
cd "$(realpath "$(dirname "$0")/..")"

case "${1:-both}" in
    both|control|auxiliary) ;;
    *) echo "Usage: $0 [both|control|auxiliary]" >&2; exit 2 ;;
esac
export HEADING_OUTPUT="$PWD/work_dirs/near24_heading_recovery"
export HEADING_RECOVERY_REFERENCE="$HEADING_OUTPUT/seed/reference.json"
export HEADING_CANDIDATE=auxiliary
export EPOCHS="${EPOCHS:-6}" LR="${LR:-0.00005}"
exec bash scripts/launch_near24_fresh_heading.sh "${1:-both}"
