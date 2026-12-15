#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$source_dir/../.." && pwd)
cache="$root/runtime/edge-target-explore/expert-four/cache/$(hostname)"
mkdir -p "$cache/tmp"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_CACHE=/mnt/workspace/Alpamayo/public/models/hf/hub
export PYTHONPATH="/mnt/workspace/Alpamayo/public/tools/alpamayo1-5/src${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$cache/tmp" XDG_CACHE_HOME="$cache" HF_HOME="$cache/hf" MPLCONFIGDIR="$cache/mpl" CUDA_CACHE_PATH="$cache/cuda"
export TORCH_EXTENSIONS_DIR="$cache/torch" TRITON_CACHE_DIR="$cache/triton" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python -Bu "$source_dir/expert_four.py" "$@"
