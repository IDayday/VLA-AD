#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
cd "$EDGE_RUN"
mode=$1
checkpoint=$2
output=$3
case "$mode" in
  predict)
    exec "$PY" -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=16 \
      code/evaluate.py predict "$checkpoint" "$output"
    ;;
  smoke)
    "$PY" -B code/evaluate.py predict "$checkpoint" "$output" --workers 0 --smoke
    "$PY" -B code/evaluate.py score "$checkpoint" "$output" --workers 1 --version 1 --smoke
    exec "$PY" -B code/evaluate.py score "$checkpoint" "$output" --workers 1 --version 2 --smoke
    ;;
  score)
    exec "$PY" -B code/evaluate.py score "$checkpoint" "$output" --workers 16 --version "$4"
    ;;
esac
