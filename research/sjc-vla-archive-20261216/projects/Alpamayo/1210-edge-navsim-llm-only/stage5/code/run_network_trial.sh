#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
exec "$PY" -B "$STAGE5/code/network_trial.py" "$@"
