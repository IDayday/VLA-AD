#!/usr/bin/env bash
set -euo pipefail
study=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
state="$study/results/nuscenes/runtime"
export TMPDIR="$state/tmp" XDG_CACHE_HOME="$state" XDG_CONFIG_HOME="$state/config"
export HF_HOME="$state/hf" HF_HUB_CACHE="$state/hf/hub" HF_ASSETS_CACHE="$state/hf/assets"
export MPLCONFIGDIR="$state/matplotlib" NUMBA_CACHE_DIR="$state/numba"
export TORCH_HOME="$state/torch" TORCHINDUCTOR_CACHE_DIR="$state/inductor"
export TRITON_CACHE_DIR="$state/triton" CUDA_CACHE_PATH="$state/cuda" NAVSIM_EXP_ROOT="$state/navsim"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
entry="$study/src/nuscenes/run_model.py"
if [[ "${1:-}" == preflight ]]; then export CUDA_VISIBLE_DEVICES=; fi
if [[ "${1:-}" == smoke-rank ]]; then entry="$study/src/nuscenes/dlc_worker.py"; shift; fi
unset PYTHONPATH
mkdir -p -- "$TMPDIR" "$MPLCONFIGDIR" "$NAVSIM_EXP_ROOT"
exec /mnt/workspace/Qwen-Drive/1125-qwen_drive_integration/work/env/bin/python -B "$entry" "$@"
