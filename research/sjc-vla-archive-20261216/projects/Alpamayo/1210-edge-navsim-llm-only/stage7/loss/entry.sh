#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../code/environment.sh"
export TMPDIR
TMPDIR=$(mktemp -d /dev/shm/edge1210-loss.XXXXXXXX)
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
export HF_HUB_DISABLE_PROGRESS_BARS=1
"$PY" -B "$stage7/loss/launch.py" run
