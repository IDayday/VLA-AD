#!/usr/bin/env bash
set -euo pipefail

pilot=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
qwen_root=${QWEN_PILOT_UPSTREAM:-/mnt/workspace/Qwen-Drive}
pilot_cache="$pilot/env/qwen-cache"
export TMPDIR="$pilot/tmp/qwen"
export XDG_CACHE_HOME="$pilot_cache" XDG_CONFIG_HOME="$pilot_cache/config"
export HF_HOME="$pilot_cache/hf" HF_HUB_CACHE="$pilot_cache/hf/hub" HF_ASSETS_CACHE="$pilot_cache/hf/assets"
export MPLCONFIGDIR="$pilot_cache/matplotlib" NUMBA_CACHE_DIR="$pilot_cache/numba"
export TORCH_HOME="$pilot_cache/torch" TORCHINDUCTOR_CACHE_DIR="$pilot_cache/inductor"
export TRITON_CACHE_DIR="$pilot_cache/triton" CUDA_CACHE_PATH="$pilot_cache/cuda"
export NAVSIM_EXP_ROOT="$pilot_cache/navsim"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
unset PYTHONPATH
mkdir -p -- "$TMPDIR" "$MPLCONFIGDIR" "$NAVSIM_EXP_ROOT"

exec "$qwen_root/1125-qwen_drive_integration/work/env/bin/python" -B "$@"
