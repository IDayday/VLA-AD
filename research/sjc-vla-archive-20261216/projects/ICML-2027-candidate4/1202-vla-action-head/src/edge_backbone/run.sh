#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
task_dir=$(cd "$source_dir/../.." && pwd)
cache_dir="$task_dir/runtime/edge_backbone/cache"
mkdir -p "$cache_dir/tmp"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_CACHE=/mnt/workspace/Alpamayo/public/models/hf/hub
export TMPDIR="$cache_dir/tmp" XDG_CACHE_HOME="$cache_dir" HF_HOME="$cache_dir/hf"
export MPLCONFIGDIR="$cache_dir/mpl" TORCH_EXTENSIONS_DIR="$cache_dir/torch"
export TRITON_CACHE_DIR="$cache_dir/triton" TORCHINDUCTOR_CACHE_DIR="$cache_dir/inductor"
python_bin=${EDGE_PYTHON:-/mnt/workspace/Alpamayo/public/envs/alpamayo-drivers-ppu22/bin/python}
exec "$python_bin" -Bu "$source_dir/extract.py" "$@"
