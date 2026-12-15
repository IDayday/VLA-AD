#!/bin/bash
EDGE_RUN=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$(dirname "$EDGE_RUN")/1127-batch4-edge-navsim-posttraining/code/environment.sh"
export EDGE_RUN
export PYTHONPATH="$EDGE_RUN/code:$PYTHONPATH"
export HF_HOME="$EDGE_RUN/work/hf" XDG_CACHE_HOME="$EDGE_RUN/work/cache"
export NUMBA_CACHE_DIR="$EDGE_RUN/work/numba" MPLCONFIGDIR="$EDGE_RUN/work/mpl"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONHASHSEED=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME/torch/kernels"
