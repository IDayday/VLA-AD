#!/usr/bin/env bash
set -euo pipefail

pilot=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
lib=/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/syslibs/usr/lib/x86_64-linux-gnu
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$pilot/env/world-motion-env/xdg" TMPDIR="$pilot/tmp/world-dynamic-native-validation"
export CUDA_CACHE_PATH="$pilot/env/world-motion-env/cuda"
export TRITON_CACHE_DIR="$pilot/env/world-motion-env/triton" TORCH_HOME="$pilot/env/world-motion-env/torch"
mkdir -p -- "$TMPDIR" "$XDG_CACHE_HOME"
unset PYTHONPATH
exec /usr/local/bin/python3.12 -B "$pilot/src/world_dynamic_native_env.py" "$@"
