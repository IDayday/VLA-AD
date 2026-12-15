#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../code/environment.sh"
cd "$EDGE_RUN"
export PYTHONPATH="$EDGE_RUN/code-fast:$PYTHONPATH"
exec "$PY" -B eval-pipeline/run.py "$@"
