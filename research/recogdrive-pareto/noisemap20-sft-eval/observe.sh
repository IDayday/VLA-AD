#!/bin/bash
# Run once per node, supplying the names exclusively owned by this node.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$HERE/code:$R/code:$G:${PYTHONPATH:-}"
node=$1
shift
python -Bu "$HERE/code/retain.py" --node "$node" "$@" &
pid=$!
python -Bu "$HERE/code/evaluate_retained.py" --node "$node" "$@"
wait "$pid"
