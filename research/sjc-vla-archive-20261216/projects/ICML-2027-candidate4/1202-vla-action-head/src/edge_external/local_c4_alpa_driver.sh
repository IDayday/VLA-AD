#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ "$1" == -B && "$2" == "$here/alpa_policy_server.py" ]]
shift 2
sft=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python
exec "$sft" -B "$here/local_c4_entry.py" actor alpasim "$@"
