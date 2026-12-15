#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /usr/local/PPU_SDK/envsetup.sh ppu
root=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining
source "$root/selection/code/env.sh"
export PYTHONPATH="$PWD/code/phase6:$PWD/code/phase5:$PYTHONPATH"
export HF_HOME="$PWD/work/phase6/fit/hf" XDG_CACHE_HOME="$PWD/work/phase6/fit/cache"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="/dev/shm/wm2-phase6-$$"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME/torch/kernels"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
mode="$1"
shift
if [[ "$mode" == dsw ]]; then
    CUDA_VISIBLE_DEVICES=0 "$PY" -B -m train dsw "$@"
else
    "$PY" -B -m torch.distributed.run --standalone --nproc-per-node 16 --module train "$mode" "$@"
fi

