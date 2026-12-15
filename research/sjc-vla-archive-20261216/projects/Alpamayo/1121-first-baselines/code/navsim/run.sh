#!/usr/bin/env bash
set -euo pipefail

code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$code/../../../env.sh"
exec /usr/local/bin/python3 -B "$code/launch.py" "$@"
