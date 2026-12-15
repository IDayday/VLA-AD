#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/../../../stage4/code/environment.sh"
export SFT_BENCHMARK_VARIANT=plain
export XDG_CACHE_HOME="$EDGE_E07_DRIVER_CACHE" CUDA_CACHE_PATH="$EDGE_E07_DRIVER_CACHE/driver-kernels"
export MPLCONFIGDIR="$EDGE_E07_DRIVER_CACHE/matplotlib"
mkdir -p "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
exec "$PY" -B "$STAGE4/code/edge_alpasim_actor.py" "$@"
