#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
source "$here/../code/environment.sh"
export PYTHONHASHSEED=20261122
cd "$EDGE_RUN"
script="$1"
shift
exec /usr/local/bin/python3 -B "$here/$script.py" "$@"
