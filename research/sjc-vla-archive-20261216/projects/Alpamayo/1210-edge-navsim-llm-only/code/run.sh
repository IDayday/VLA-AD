#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
cd "$TASK"
exec "$PY" -B "$TASK/code/campaign.py"
