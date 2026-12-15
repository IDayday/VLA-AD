#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
if [[ $1 == train || $1 == smoke16 ]]; then
    export TMPDIR
    TMPDIR=$(mktemp -d /dev/shm/edge1210-s7.XXXXXXXX)
    trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
    "$PY" -B "$stage7/code/campaign_stage7_v2.py" "$@"
else
    exec "$PY" -B "$stage7/code/campaign_stage7_v2.py" "$@"
fi
