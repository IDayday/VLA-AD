#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../code/environment.sh"
cd "$EDGE_RUN"
export EDGE_VLA_PY="$PY" PYTHONHASHSEED=20261122
export PYTHONPATH="/mnt/workspace/compute-pool:$PYTHONPATH"
exec /usr/local/bin/python3 -B benchmarks/closed_loop.py "$@"
