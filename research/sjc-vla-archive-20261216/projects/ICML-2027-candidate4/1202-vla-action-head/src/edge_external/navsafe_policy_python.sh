#!/usr/bin/env bash
set -euo pipefail
export C4_NAVSAFE_HOST_PYTHON=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "$here/../navsafe_candidate_python.sh" "$@"
