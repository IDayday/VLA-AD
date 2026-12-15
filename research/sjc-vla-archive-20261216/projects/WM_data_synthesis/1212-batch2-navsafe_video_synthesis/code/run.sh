#!/usr/bin/env bash
set -eo pipefail

task_root=$(cd "$(dirname "$0")/.." && pwd)
batch1="$task_root/../1211-batch1-edge_six_view_synthesis"
edge="$task_root/../../Alpamayo/1127-batch4-edge-navsim-posttraining"
script=$1
shift
cd "$task_root"

export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
old_deps="$batch1/work/runtime"
if [[ "$script" == edge_acceptance || "$script" == verify_index ]]; then
    source /usr/local/PPU_SDK/envsetup.sh ppu
    source "$edge/code/environment.sh"
    export PYTHONPATH="$task_root/../../Alpamayo/1210-edge-navsim-llm-only/code:$PYTHONPATH"
else
    if [[ "$script" == render_shard ]]; then
        source /usr/local/PPU_SDK/envsetup.sh ppu
    fi
    export PYTHONPATH="$old_deps/deps-vace-compat:$old_deps/deps-vace:$old_deps/deps"
fi
export HF_HOME="$task_root/work/cache/hf" HF_HUB_CACHE="$task_root/work/cache/hf/hub"
export XDG_CACHE_HOME="$task_root/work/cache" TORCH_HOME="$task_root/work/cache/torch"
export MPLCONFIGDIR="$task_root/work/cache/mpl" TMPDIR="$task_root/work/cache/tmp"
mkdir -p "$TMPDIR"
export PYTHONPATH="$task_root/code:$batch1/code${PYTHONPATH:+:$PYTHONPATH}"
exec "$edge/work/ppu-venv/bin/python" -B -u "code/$script.py" "$@"
