#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/environment.sh"
export PYTHONPATH="$STAGE/native-navtest/code:$PYTHONPATH"
cd "$STAGE3"
exec "$PY" -B "$HERE/g2_native_navtest.py" "$@"
