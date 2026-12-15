#!/usr/bin/env bash
set -euo pipefail

pilot=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
lib=/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/syslibs/usr/lib/x86_64-linux-gnu
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$pilot/env/world-view/xdg" XDG_CONFIG_HOME="$pilot/env/world-view/config"
export TMPDIR="$pilot/tmp/world-views" CUDA_CACHE_PATH="$pilot/env/world-view/cuda"
export TRITON_CACHE_DIR="$pilot/env/world-view/triton" TORCH_HOME="$pilot/env/world-view/torch"
mkdir -p -- "$TMPDIR" "$XDG_CACHE_HOME"
unset PYTHONPATH
entry=${WORLD_VIEW_ENTRY:-world_view_render.py}
case "$entry" in
  world_view_render.py|world_motion_render.py) ;;
  *) exit 2 ;;
esac
exec /usr/local/bin/python3.12 -B "$pilot/src/$entry" "$@"
