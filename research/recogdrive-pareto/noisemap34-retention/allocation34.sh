#!/usr/bin/env bash
set -eo pipefail
umask 077
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${1:?private R34 environment file}"
worker="${2:?unique R34 worker name}"
export R34_DEP="$OUT34/private/runtime/${HOSTNAME}/dependencies"
mkdir -p "$R34_DEP"
if [[ ! -e "$R34_DEP/ready" ]]; then
  tar xf "$INPUT_ROOT/deps.tar" -C "$R34_DEP"
  tar xf "$INPUT_ROOT/peft.tar" -C "$R34_DEP"
  tar xf "$INPUT_ROOT/dual19/private/py.tar" -C "$R34_DEP"
  touch "$R34_DEP/ready"
fi
export PYTHONPATH="$R34_DEP:${PYTHONPATH:-}"
cd "$here"
exec python -Bu node34.py --worker "$worker"
