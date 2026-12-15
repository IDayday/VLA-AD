#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
mode=$1
shift
if [[ "$mode" != dsw-eval ]]; then
    node=$(hostname)
    if ! grep -Fxq "${node%-master-0}" "$LOOP_TASK/configs/nodes.txt"; then
        echo "LoopVLA batch 1 does not use node $node" >&2
        exit 2
    fi
fi
cd "$LOOP_TASK"
mkdir -p "$LOOP_TASK/work/cache/torch/kernels"
case "$mode" in
    enroll)
        exec "$PY" -B "$LOOP_TASK/code/enroll.py" "$@"
        ;;
    train|train-smoke)
        export TMPDIR="/dev/shm/loopvla-b1-$node"
        mkdir -p "$TMPDIR"
        args=("$@")
        if [[ "$mode" == train-smoke ]]; then
            args+=(--smoke)
        fi
        exec "$PY" -B -m torch.distributed.run --standalone --nproc-per-node 16 \
            "$LOOP_TASK/code/training.py" "${args[@]}"
        ;;
    eval|dsw-eval)
        exec "$PY" -B "$LOOP_TASK/code/evaluate.py" "$@"
        ;;
    *)
        echo "Unknown mode: $mode" >&2
        exit 2
        ;;
esac
