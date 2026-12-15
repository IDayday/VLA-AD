#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
node=$(hostname)
if ! grep -Fxq "${node%-master-0}" "$LOOP_TASK/configs/nodes.txt"; then
    echo "LoopVLA batch 1 does not use node $node" >&2
    exit 2
fi
cd "$LOOP_TASK"
export TMPDIR="/dev/shm/loopvla-b1-phase2-depth-followup-$node"
mkdir -p "$TMPDIR" "$LOOP_TASK/work/cache/torch/kernels"
exec "$PY" -B -m torch.distributed.run --standalone --nproc-per-node 16 \
    "$LOOP_TASK/code/depth_followup_train.py" "$@"
