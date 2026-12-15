#!/usr/bin/env bash
set -eo pipefail

wm_task=$(cd "$(dirname "$0")/.." && pwd)
wm_edge=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining
wm_mode=$1
shift
cd "$wm_task"

if [[ "$wm_mode" == edge ]]; then
    source "$wm_edge/code/environment.sh"
else
    export PYTHONPATH="$wm_task/work/runtime/deps-vace-compat:$wm_task/work/runtime/deps-vace:$wm_task/work/runtime/deps"
fi
export HF_HOME="$wm_task/work/cache/hf" HF_HUB_CACHE="$wm_task/work/cache/hf/hub"
export TORCH_HOME="$wm_task/work/cache/torch" XDG_CACHE_HOME="$wm_task/work/cache"
export MPLCONFIGDIR="$wm_task/work/cache/mpl" TMPDIR="$wm_task/work/cache/tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR"

case "$wm_mode" in
    vace | vace-parallel | edge) source /usr/local/PPU_SDK/envsetup.sh ppu ;;
esac
case "$wm_mode" in
    vace) wm_script=run_vace.py ;;
    vace-parallel) wm_script=parallel_vace.py ;;
    edge) wm_script=edge_smoke.py ;;
    camera) wm_script=camera.py ;;
    select) wm_script=select_scenes.py ;;
    score) wm_script=score_edited.py ;;
    package) wm_script=package_edge.py ;;
    review) wm_script=preview.py ;;
    *) printf 'Unknown stage %s\n' "$wm_mode" >&2; exit 2 ;;
esac
exec "$wm_edge/work/ppu-venv/bin/python" -B -u "code/$wm_script" "$@"
