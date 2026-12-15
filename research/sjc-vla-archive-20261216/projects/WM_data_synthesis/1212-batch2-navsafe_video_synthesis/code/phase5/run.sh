#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /usr/local/PPU_SDK/envsetup.sh ppu
root=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining
source "$root/selection/code/env.sh"
export PYTHONPATH="$PWD/code/phase5:$PYTHONPATH"
export HF_HOME="$PWD/work/phase5/hf" XDG_CACHE_HOME="$PWD/work/phase5/cache"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="/dev/shm/wm2-phase5-$$"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME/torch/kernels"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
mode="$1"
shift
if [[ "$mode" == dsw ]]; then
    CUDA_VISIBLE_DEVICES=0 "$PY" -B code/phase5/train.py dsw "$@"
else
    "$PY" -B -m torch.distributed.run --standalone --nproc-per-node 16 code/phase5/train.py "$mode" "$@"
fi
