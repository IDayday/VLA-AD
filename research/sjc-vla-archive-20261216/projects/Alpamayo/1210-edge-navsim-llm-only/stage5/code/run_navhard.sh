#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/environment.sh"
export PYTHONPATH="$here/../../stage4/code:$here/../../stage2/code:$PYTHONPATH"
exec /usr/local/bin/python3 -B "$here/navhard_stage5.py" "$@"
