#!/usr/bin/env bash
# One-factor fresh experiment: learned + proposal shape hypotheses versus V7 control.
set -euo pipefail
PROJECT_DIR="$(realpath "$(dirname "$0")/..")"
cd "$PROJECT_DIR"
if (( $# )); then
  echo 'This controlled launcher takes no extra training arguments. Use ROOT, OUT, YOLO26_WEIGHTS or WORKERS as documented.' >&2
  exit 1
fi
export V10_ARM=shapes
export REVIEW_DIR="${REVIEW_DIR:-$PROJECT_DIR/datasets/combined_bags_camera_ray_manual_review_v7}"
export AUDIT_DIR="${AUDIT_DIR:-$PROJECT_DIR/analysis/v10_manual_review_v7}"
export OUT="${OUT:-$PROJECT_DIR/work_dirs/raybev_v10_medium_v7_shapes}"
"${PYTHON:-python}" scripts/verify_v10_v7_shapes.py
for name in last.pt best_map.pt best_heading.pt history.jsonl epochs.csv; do
  if [[ -e "$OUT/$name" ]]; then
    echo "Refusing to overwrite or append to an existing experiment: $OUT/$name. Choose a NEW OUT directory." >&2
    exit 1
  fi
done
exec bash scripts/launch_v10_v7.sh
