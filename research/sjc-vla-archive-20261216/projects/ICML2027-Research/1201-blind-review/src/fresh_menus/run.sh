#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
pilot="$root/../1130-idea-pilot"
scratch="$root/tmp/fresh-menus/process/${FRESH_MENU_SANDBOX:-local}"
alpa=/mnt/workspace/Alpamayo
export TMPDIR="$scratch/tmp" XDG_CACHE_HOME="$scratch/xdg" XDG_CONFIG_HOME="$scratch/config"
export HF_HOME="$scratch/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="$scratch/matplotlib" NUMBA_CACHE_DIR="$scratch/numba" TORCH_HOME="$scratch/torch"
export TMP="$TMPDIR" TRITON_CACHE_DIR="$scratch/triton" CUDA_CACHE_PATH="$scratch/cuda" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
export NAVSIM_EXP_ROOT="$scratch/navsim" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME/torch/kernels"
script="$root/src/fresh_menus/pipeline.py"
qwen=/mnt/workspace/Qwen-Drive/1125-qwen_drive_integration/work/env/bin/python
unset PYTHONPATH
case "${1:-}" in
  qwen|pack) exec "$qwen" -B "$script" "$@" ;;
  alpa)
    export HF_HUB_CACHE="$pilot/env/alpa15-motion/hf/hub"
    export PYTHONPATH="$alpa/public/tools/alpamayo1-5/src:$alpa/public/tools/alpamayo2-edge/src:$pilot/env/alpa15-motion/compat"
    exec "$alpa/bin/with-team-weights-readonly" "$alpa/public/envs/alpamayo-drivers-ppu22/bin/python" -B "$script" "$@" ;;
  render|score)
    lib="$alpa/1121-first-baselines/work/hugsim/runtime/syslibs/usr/lib/x86_64-linux-gnu"
    export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec /usr/local/bin/python3.12 -B "$script" "$@" ;;
  freeze) exec /usr/local/bin/python3.12 -B "$script" "$@" ;;
  *) exit 2 ;;
esac
