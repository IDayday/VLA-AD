#!/usr/bin/env bash
# Existing allocated node only. Scientific inputs and outputs stay isolated.
set -Eeo pipefail
umask 077
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${1:?private R36 environment file}"
mkdir -p "$OUT36/private" "$OUT36/logs"
exec 8>"$OUT36/private/node.lock"
flock -n 8
restore_load() {
  python -B "$RESERVE36_ROOT/control.py" load --slot "$RESERVE36_SLOT" --wait-seconds 45 >"$OUT36/logs/load-restored.json" 2>&1 || true
}
trap restore_load EXIT
python -B "$RESERVE36_ROOT/control.py" pause --slot "$RESERVE36_SLOT" --wait-seconds 45 >"$OUT36/logs/load-paused.json"
export R36_DEP="$OUT36/private/runtime/${HOSTNAME}/dependencies"
mkdir -p "$R36_DEP"
if [[ ! -e "$R36_DEP/ready" ]]; then
  tar xf "$INPUT_ROOT/deps.tar" -C "$R36_DEP"
  tar xf "$INPUT_ROOT/peft.tar" -C "$R36_DEP"
  tar xf "$INPUT_ROOT/dual19/private/py.tar" -C "$R36_DEP"
  touch "$R36_DEP/ready"
fi
export PYTHONPATH="$R36_DEP:${PYTHONPATH:-}"
cd "$here"
python -Bu supervise36.py
