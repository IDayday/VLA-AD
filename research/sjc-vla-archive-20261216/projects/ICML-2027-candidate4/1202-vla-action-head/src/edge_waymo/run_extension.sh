#!/usr/bin/env bash
set -euo pipefail
src_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
task_dir=$(cd "$src_dir/../.." && pwd)
team_dir=/mnt/workspace/Alpamayo/1127-wod-e2e-adaptation
sft_python=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python
local_cache="$task_dir/runtime/edge-waymo/cache/$(hostname)"
mkdir -p "$local_cache/tmp"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_CACHE=/mnt/workspace/Alpamayo/public/models/hf/hub
export PYTHONPATH="/mnt/workspace/Alpamayo/public/tools/alpamayo1-5/src${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$local_cache/tmp" XDG_CACHE_HOME="$local_cache" HF_HOME="$local_cache/hf"
export CUDA_CACHE_PATH="$local_cache/cuda"
export TORCH_EXTENSIONS_DIR="$local_cache/torch" TRITON_CACHE_DIR="$local_cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$local_cache/inductor"

operation=$1
shift
case "$operation" in
  feature)
    exec "$sft_python" -Bu "$src_dir/features_replay.py" "$@"
    ;;
  score)
    revision=$(cat "$team_dir/runtime/waymo-revision")
    export PYTHONPATH="$team_dir/runtime/proto:$team_dir/runtime/waymo-open-dataset-$revision/src"
    exec "$team_dir/runtime/cpu/bin/python" -Bu "$src_dir/extension_heads.py" score "$@"
    ;;
  *)
    exec "$sft_python" -Bu "$src_dir/extension_heads.py" "$operation" "$@"
    ;;
esac
