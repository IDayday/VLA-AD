#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../../code/environment.sh"
export EDGE_BENCHMARK_EVAL_SEED=20261126 PYTHONHASHSEED=20261126
export PYTHONPATH="$EDGE_RUN/benchmarks/reseed:$EDGE_RUN/code-fast:$PYTHONPATH"
cd "$EDGE_RUN"
exec "$PY" -B benchmarks/reseed/recover_navhard.py "$@"
