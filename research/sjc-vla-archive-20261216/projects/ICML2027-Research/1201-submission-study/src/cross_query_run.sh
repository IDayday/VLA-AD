#!/usr/bin/env bash
set -euo pipefail
t=$(cd -- "$(dirname -- "$0")/.." && pwd)
tmp="$t/tmp/cross-query"
mkdir -p "$tmp"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$tmp" XDG_CACHE_HOME="$tmp/cache" NUMBA_CACHE_DIR="$tmp/numba" MPLCONFIGDIR="$tmp/mpl"
export CUDA_CACHE_PATH="$tmp/cuda" TORCH_HOME="$tmp/torch" HF_HOME="$tmp/hf" HF_HUB_OFFLINE=1
lib=/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/syslibs/usr/lib/x86_64-linux-gnu
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset PYTHONPATH
exec /usr/local/bin/python3.12 -B "$t/src/cross_acquire.py" "$@"
