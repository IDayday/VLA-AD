#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/environment.sh"
export PYTHONPATH="$STAGE/native-navtest/code:$PYTHONPATH"
cd "$STAGE4"
exec "$PY" -B "$HERE/navtest_seeds.py" "$@"
