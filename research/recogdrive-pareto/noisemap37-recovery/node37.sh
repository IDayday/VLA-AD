#!/usr/bin/env bash
# R37-only resource entry; existing scientific outputs and dependencies are read only.
set -Eeo pipefail
umask 077
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${1:?private R37 environment file}"
mkdir -p "$OUT37/private" "$OUT37/logs"
exec 8>"$OUT37/private/node.lock"
flock -n 8
restore_load() {
  python -B "$RESERVE36_ROOT/control.py" load --slot "$RESERVE36_SLOT" --wait-seconds 45 >"$OUT37/logs/load-restored.json" 2>&1 || true
}
trap restore_load EXIT
python -B "$RESERVE36_ROOT/control.py" pause --slot "$RESERVE36_SLOT" --wait-seconds 45 >"$OUT37/logs/load-paused.json"
# Reuse the dependency directory from the successful R36 allocation in place.
# No writes, archive extraction, dependency installation or old service startup.
export R36_DEP="$OUT36/private/runtime/${HOSTNAME}/dependencies"
export PYTHONPATH="$R36_DEP:${PYTHONPATH:-}"
cd "$here"
python -Bu supervise37.py
