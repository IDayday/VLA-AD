#!/usr/bin/env bash
set -euo pipefail
pkg=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
pilot="$pkg/../1130-idea-pilot"
alpa=/mnt/workspace/Alpamayo
cache="$pkg/results/nuscenes/cross-hug/runtime/env"
export TMPDIR="$cache/tmp" XDG_CACHE_HOME="$cache/xdg" XDG_CONFIG_HOME="$cache/config"
export HF_HOME="$cache/hf" HF_HUB_CACHE="$pilot/env/alpa15-motion/hf/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="$cache/matplotlib" NUMBA_CACHE_DIR="$cache/numba" TORCH_HOME="$cache/torch" TOKENIZERS_PARALLELISM=false
export TMP="$TMPDIR" TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
script="$pkg/src/nuscenes/cross_hug.py"
case "${1:-}" in
  freeze) unset PYTHONPATH; exec python -B "$script" "$@" ;;
  preflight|infer)
    if [[ "$1" == preflight ]]; then export CUDA_VISIBLE_DEVICES=; fi
    export PYTHONPATH="$alpa/public/tools/alpamayo1-5/src:$alpa/public/tools/alpamayo2-edge/src:$pilot/env/alpa15-motion/compat"
    exec "$alpa/bin/with-team-weights-readonly" "$alpa/public/envs/alpamayo-drivers-ppu22/bin/python" -B "$script" "$@" ;;
  render|evaluate)
    lib="$alpa/1121-first-baselines/work/hugsim/runtime/syslibs/usr/lib/x86_64-linux-gnu"
    export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    unset PYTHONPATH
    exec /usr/local/bin/python3.12 -B "$script" "$@" ;;
  *) exit 2 ;;
esac
