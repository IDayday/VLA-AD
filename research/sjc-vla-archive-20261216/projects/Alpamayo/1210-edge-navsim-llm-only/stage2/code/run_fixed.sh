#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
cd "$STAGE"
exec "$PY" -B "$STAGE/code/fixed_job.py" "$@"
