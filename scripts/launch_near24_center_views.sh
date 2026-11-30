#!/usr/bin/env bash
set -euo pipefail
cd "$(realpath "$(dirname "$0")/..")"
case "${1:-}" in
  control) probability=0 ;;
  neighbor) probability=0.5 ;;
  *) echo 'Usage: bash scripts/launch_near24_center_views.sh {control|neighbor}' >&2; exit 2 ;;
esac
arm="$1"
shift
export OUT="${OUT:-$PWD/work_dirs/near24_center_views/$arm}"
manifest="${CENTER_VIEW_MANIFEST:-$PWD/work_dirs/near24_center_views/eligible.json}"
exec bash scripts/launch_near24_lidar_heading.sh reviewed "$@" --diverse-heavy-sampling \
  --heavy-objectness-multiplier 1 --center-view-manifest "$manifest" --center-view-probability "$probability"
