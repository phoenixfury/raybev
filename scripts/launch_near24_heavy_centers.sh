#!/usr/bin/env bash
set -euo pipefail
cd "$(realpath "$(dirname "$0")/..")"
case "${1:-}" in
  control) multiplier=1 ;;
  weighted) multiplier=2 ;;
  *) echo 'Usage: bash scripts/launch_near24_heavy_centers.sh {control|weighted}' >&2; exit 2 ;;
esac
arm="$1"
shift
export OUT="${OUT:-$PWD/work_dirs/near24_heavy_centers/$arm}"
exec bash scripts/launch_near24_lidar_heading.sh reviewed --diverse-heavy-sampling --heavy-objectness-multiplier "$multiplier" "$@"
