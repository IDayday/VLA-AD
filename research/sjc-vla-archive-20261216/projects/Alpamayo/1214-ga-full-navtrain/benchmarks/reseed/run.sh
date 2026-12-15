#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../../code/environment.sh"
cd "$EDGE_RUN"
export EDGE_BENCHMARK_EVAL_SEED="$2" PYTHONHASHSEED="$2"
export PYTHONPATH="$EDGE_RUN/benchmarks/reseed:$EDGE_RUN/code-fast:$PYTHONPATH"
exec "$PY" -B benchmarks/reseed/run.py "$@"
