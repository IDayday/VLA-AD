#!/usr/bin/env bash
set -euo pipefail

task=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
work=$(cd "$task/../.." && pwd)
runtime="$task/cache/chainflow-85k"
source_checkout="$runtime/official-src"
nav_deps="$work/Alpamayo/1121-first-baselines/work/navsim/deps"
map_deps="$work/Alpamayo/1121-first-baselines/work/hugsim/runtime/deps"

panel="${1:?Expected panel name}"
world="${2:?Expected local GPU count}"
output="${3:?Expected run output directory}"
python_bin="${CHAINFLOW_PYTHON:-python3}"

export PYTHONPATH="$source_checkout:$source_checkout/nuplan-devkit:$runtime/deps:$nav_deps:$map_deps:$task/cache/vlm-deps"
export PYTHONDONTWRITEBYTECODE=1
export NUPLAN_MAPS_ROOT=/mnt/data/navsim/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export CHAINFLOW_ENABLE_RAY=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HYDRA_FULL_ERROR=1
export XDG_CACHE_HOME="$runtime/xdg" HF_MODULES_CACHE="$runtime/hf_modules"
export TMPDIR="$runtime/tmp" TORCH_HOME="$runtime/xdg/torch" MPLCONFIGDIR="$runtime/xdg/matplotlib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$output" "$MPLCONFIGDIR"
cd "$source_checkout"

"$python_bin" -B "$task/src/chainflow_85k.py" verify-inputs
if [[ "$world" == 1 ]]; then
  "$python_bin" -B "$task/src/chainflow_85k.py" predict --panel "$panel" --output "$output"
else
  "$python_bin" -B -m torch.distributed.run --standalone --nproc-per-node="$world" \
    "$task/src/chainflow_85k.py" predict --panel "$panel" --output "$output"
fi
"$python_bin" -B "$task/src/chainflow_85k.py" merge --panel "$panel" --output "$output" --world "$world"
