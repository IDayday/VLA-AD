#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
cd "$STAGE3"
exec "$PY" -B "$STAGE3/code/vit_job.py" "$@"
