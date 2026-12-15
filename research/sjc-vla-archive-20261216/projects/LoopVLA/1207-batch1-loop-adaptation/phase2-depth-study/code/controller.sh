#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
exec "$PY" -B -u "$LOOP_TASK/code/dispatch.py" >> "$LOOP_TASK/records/controller.log" 2>&1
