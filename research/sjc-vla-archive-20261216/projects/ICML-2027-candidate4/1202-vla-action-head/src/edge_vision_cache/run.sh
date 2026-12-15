#!/usr/bin/env bash
set -euo pipefail
src_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root_dir=$(cd "$src_dir/../.." && pwd)
run_dir="$root_dir/runtime/edge-vision-cache"
mkdir -p "$run_dir/cache/tmp"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_CACHE=/mnt/workspace/Alpamayo/public/models/hf/hub
export TMPDIR="$run_dir/cache/tmp" XDG_CACHE_HOME="$run_dir/cache" HF_HOME="$run_dir/cache/hf"
export CUDA_CACHE_PATH="$run_dir/cache/cuda"
export TORCH_EXTENSIONS_DIR="$run_dir/cache/torch" TRITON_CACHE_DIR="$run_dir/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$run_dir/cache/inductor"
probe_mode=${1:-real_probe.py}
case "$probe_mode" in
  real_probe.py|cpu_probe.py) ;;
  *) exit 64 ;;
esac
exec /mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python -Bu "$src_dir/$probe_mode"
