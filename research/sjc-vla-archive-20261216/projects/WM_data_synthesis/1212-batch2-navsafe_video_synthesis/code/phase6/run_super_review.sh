#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /usr/local/PPU_SDK/envsetup.sh ppu
root=/mnt/workspace/LoopVLA/1207-batch2-super-navsim-labeling/work
export PYTHONPATH="$PWD/code/phase6:$root/deps:$root/alpamayo2/src"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME="$PWD/work/phase6/cache" HF_HOME="$PWD/work/phase6/cache/hf"
mkdir -p "$XDG_CACHE_HOME/torch/kernels"
exec "$root/ppu-runtime/bin/python" -B -u code/phase6/arbiter.py "$@"

