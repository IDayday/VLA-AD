#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
exec "$PY" -B "$stage7/code/campaign_stage7.py" "$@"
