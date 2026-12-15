#!/usr/bin/env bash
set -euo pipefail

pilot=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
lib=/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/syslibs/usr/lib/x86_64-linux-gnu
cache="$pilot/env/alpa15-motion-render"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$cache/xdg" XDG_CONFIG_HOME="$cache/config"
export TMPDIR="$pilot/tmp/alpa15-motion-render" CUDA_CACHE_PATH="$cache/cuda"
export TRITON_CACHE_DIR="$cache/triton" TORCH_HOME="$cache/torch"
mkdir -p -- "$TMPDIR" "$XDG_CACHE_HOME"
unset PYTHONPATH
exec /usr/local/bin/python3.12 -B "$pilot/src/alpa15_motion_render.py" "$@"
