#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../code/environment.sh"
TEAM_DRIVER=/mnt/data/alpasim/0.197.0-ppu22/public/envs/alpamayo-drivers-ppu22/lib/python3.12/site-packages
export PYTHONPATH="$PYTHONPATH:$TEAM_DRIVER"
export XDG_CACHE_HOME="$EDGE_BENCH_CACHE" CUDA_CACHE_PATH="$EDGE_BENCH_CACHE/driver-kernels"
mkdir -p "$CUDA_CACHE_PATH"
exec "$PY" -B "$EDGE_RUN/benchmarks/alpasim_actor.py" "$@"
