#!/usr/bin/env bash
set -euo pipefail
study=$(cd -- "$(dirname -- "$0")/.." && pwd)
mode=$1
shift
cache="$study/env/hug-process"
scratch="$study/tmp/hug-process"
mkdir -p "$cache" "$scratch"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TMPDIR="$scratch" XDG_CACHE_HOME="$cache" XDG_CONFIG_HOME="$cache/config"
export HF_HOME="$cache/hf" TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TORCH_HOME="$cache/torch" TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton"
export CUDA_CACHE_PATH="$cache/cuda" NUMBA_CACHE_DIR="$cache/numba" MPLCONFIGDIR="$cache/matplotlib"
export NAVSIM_EXP_ROOT="$cache/navsim" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONPATH
case "$mode" in
  decode) exec /mnt/workspace/Qwen-Drive/1125-qwen_drive_integration/work/env/bin/python -B "$study/src/hug_candidates.py" "$@" ;;
  verify) exec /mnt/workspace/Qwen-Drive/1125-qwen_drive_integration/work/env/bin/python -B "$study/src/hug_accept.py" "$@" ;;
  engine|choice|native_verify)
    lib=/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/syslibs/usr/lib/x86_64-linux-gnu
    export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    script=hug_runner
    if [[ $mode == choice ]]; then script=hug_choice; fi
    if [[ $mode == native_verify ]]; then script=hug_native_accept; fi
    exec /usr/local/bin/python3.12 -B "$study/src/$script.py" "$@" ;;
  *) echo "Expected decode or engine" >&2 ; exit 2 ;;
esac
