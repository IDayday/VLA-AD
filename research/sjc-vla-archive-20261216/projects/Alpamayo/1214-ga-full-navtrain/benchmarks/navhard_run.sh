#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../code/environment.sh"
cd "$EDGE_RUN"
export PYTHONHASHSEED=20261122
export PYTHONPATH="$EDGE_RUN/code-fast:$PYTHONPATH"
exec "$PY" -B benchmarks/navhard_run.py "$@"
