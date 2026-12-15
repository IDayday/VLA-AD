#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../code/environment.sh"
export PYTHONPATH="$stage7/extension:$stage7/loss:$PYTHONPATH"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TMPDIR
TMPDIR=$(mktemp -d /dev/shm/edge1210-seed22.XXXXXXXX)
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
"$PY" -B "$stage7/extension/seed22.py" "$@"
