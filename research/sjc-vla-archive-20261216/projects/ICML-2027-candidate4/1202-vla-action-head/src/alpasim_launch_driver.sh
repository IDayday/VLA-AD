#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
arg=${!#}
[[ "$arg" =~ ^port=([0-9]+)$ ]] || exit 2
port=${BASH_REMATCH[1]}
args=("${@:1:$#-1}")
base=/mnt/workspace/Alpamayo/1121-first-baselines
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$base/recogdrive:$base/recogdrive/vendor:$src"
exec "${C4_ALPASIM_DRIVER_PYTHON:-$base/work/recogdrive/env/bin/python}" -B "$src/alpasim_adapter.py" "${args[@]}" --port "$port"
