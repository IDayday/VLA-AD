#!/bin/bash
set -euo pipefail
source /mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/code/environment.sh
export EDGE_RUN=/mnt/workspace/Alpamayo/1214-batch2-edge-navsim-drivor
export PYTHONPATH="$EDGE_RUN/code:$PYTHONPATH:/mnt/data/alpasim/0.197.0-ppu22/public/envs/alpamayo-drivers-ppu22/lib/python3.12/site-packages"
export XDG_CACHE_HOME="$ALPASIM_WORK_DIR/cache/ga2"
export HF_HOME="$XDG_CACHE_HOME/hf" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/kernels" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
mkdir -p "$HF_HOME" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH"
exec "$PY" -B -u "$EDGE_RUN/benchmarks/alpasim_actor.py" "$@"
