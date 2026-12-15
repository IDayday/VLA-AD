#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
mode=$1
group=$2
out=$3
shift 3
cd "$EDGE_RUN"
case "$mode" in
  dsw)
    exec "$PY" -B code/train.py "$group" "$out" --smoke --steps 3 --workers 0 --verify "$@"
    ;;
  smoke16)
    exec "$PY" -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=16 \
        code/train.py "$group" "$out" --smoke --steps 12 "$@"
    ;;
  train16)
    exec "$PY" -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=16 \
        code/train.py "$group" "$out" "$@"
    ;;
  *)
    exit 2
    ;;
esac
