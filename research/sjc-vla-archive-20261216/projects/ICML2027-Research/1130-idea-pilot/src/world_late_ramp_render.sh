#!/usr/bin/env bash
set -euo pipefail

pilot=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
lib=/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/syslibs/usr/lib/x86_64-linux-gnu
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$pilot/tmp/world-late-ramp" XDG_CACHE_HOME="$pilot/env/world-late-ramp/xdg"
export XDG_CONFIG_HOME="$pilot/env/world-late-ramp/config" CUDA_CACHE_PATH="$pilot/env/world-late-ramp/cuda"
export TRITON_CACHE_DIR="$pilot/env/world-late-ramp/triton" TORCH_HOME="$pilot/env/world-late-ramp/torch"
mkdir -p -- "$TMPDIR" "$XDG_CACHE_HOME"
unset PYTHONPATH
exec /usr/local/bin/python3.12 -B "$pilot/src/world_late_ramp.py" render "$@"
