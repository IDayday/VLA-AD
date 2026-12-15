#!/usr/bin/env bash
set -euo pipefail

study=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cache="$study/env/native/runtime"
export TMPDIR="$study/tmp/native/qwen"
export XDG_CACHE_HOME="$cache" XDG_CONFIG_HOME="$cache/config"
export HF_HOME="$cache/hf" HF_HUB_CACHE="$cache/hf/hub" HF_ASSETS_CACHE="$cache/hf/assets"
export MPLCONFIGDIR="$cache/matplotlib" NUMBA_CACHE_DIR="$cache/numba"
export TORCH_HOME="$cache/torch" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda"
export NAVSIM_EXP_ROOT="$cache/navsim"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONPATH
mkdir -p -- "$TMPDIR" "$MPLCONFIGDIR" "$NAVSIM_EXP_ROOT"
exec /mnt/workspace/Qwen-Drive/1125-qwen_drive_integration/work/env/bin/python -B "$@"
