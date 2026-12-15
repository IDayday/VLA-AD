#!/usr/bin/env bash
set -euo pipefail

pilot=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
hugsim_runtime=/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime
lib="$hugsim_runtime/syslibs/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$pilot/env/hugsim/xdg" XDG_CONFIG_HOME="$pilot/env/hugsim/config"
export TMPDIR="$pilot/tmp/hugsim" CUDA_CACHE_PATH="$pilot/env/hugsim/cuda"
export TRITON_CACHE_DIR="$pilot/env/hugsim/triton" TORCH_HOME="$pilot/env/hugsim/torch"
mkdir -p -- "$TMPDIR" "$XDG_CACHE_HOME"
unset PYTHONPATH
if [[ ${1:-} == managed ]]; then
  shift
  exec /usr/local/bin/python3.12 -B "$pilot/src/qwen_hugsim_handoff.py" "$@"
fi
exec /usr/local/bin/python3.12 -B "$pilot/src/qwen_hugsim_extension.py" "$@"
