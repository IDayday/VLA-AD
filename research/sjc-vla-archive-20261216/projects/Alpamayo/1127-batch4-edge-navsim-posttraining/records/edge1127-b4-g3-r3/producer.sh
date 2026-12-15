#!/bin/bash
set -euo pipefail
opt=$(cd "$(dirname "$0")/.." && pwd)
source "$opt/../code/environment.sh"
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$opt/code:$PYTHONPATH"
exec "$PY" -B "$opt/code/build_cache.py" --workers "$1"
