#!/usr/bin/env bash
set -euo pipefail
cd "$(realpath "$(dirname "$0")/..")"
export PYTHON="${PYTHON:-/home/mostafa/.conda/envs/openmmlab/bin/python}"
export NPROC_PER_NODE=1 BATCH_SIZE="${BATCH_SIZE:-2}" WORKERS="${WORKERS:-3}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export INIT_CHECKPOINT="$PWD/work_dirs/near24_heading_finetune/control/best_reliable.pt"
run=work_dirs/near24_camera_teacher
teacher="$PWD/$run/teacher.json"
test -s "$teacher"
for arm in smoke candidate control; do
    if [[ -e "$run/$arm/last.pt" ]]; then
        echo "Existing checkpoint in $run/$arm" >&2
        exit 1
    fi
done
OUT="$run/smoke" EPOCHS=1 WORKERS=0 bash scripts/launch_near24_heading_finetune.sh control \
    --camera-heading-teacher "$teacher" --max-train-batches 32 --max-val-batches 3 >"$run/smoke.log" 2>&1
"$PYTHON" -c 'import json,sys; row=json.loads(open(sys.argv[1]).readline()); assert row["train"]["components"]["camera_teacher"] > 0' "$run/smoke/history.jsonl"
OUT="$run/candidate" bash scripts/launch_near24_heading_finetune.sh control \
    --camera-heading-teacher "$teacher" >"$run/candidate.log" 2>&1
OUT="$run/control" bash scripts/launch_near24_heading_finetune.sh control >"$run/control.log" 2>&1
