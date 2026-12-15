#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ "$1" == -B && "$2" == */1202-vla-action-head/src/edge_external/alpa_policy_server.py ]]
shift 2
exec /mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python -Bu "$here/alpa.py" actor "$@"
