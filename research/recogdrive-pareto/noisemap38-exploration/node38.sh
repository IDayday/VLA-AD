#!/usr/bin/env bash
set -Eeo pipefail
umask 077
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${1:?private R38 environment file}"
export R36_DEP="$OUT36/private/runtime/${HOSTNAME}/dependencies"
export PYTHONPATH="$R36_DEP:${PYTHONPATH:-}"
cd "$here"
exec python -Bu node38.py
