#!/usr/bin/env bash
# Source the task environment from an entry point in code/.
task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
shared="${QWEN_DRIVE_ALPAMAYO_ROOT:-/mnt/workspace/Alpamayo}"
export QWEN_DRIVE_ALPAMAYO_ROOT="$shared"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
cache_root="${QWEN_DRIVE_RUN_CACHE:-$task/work}"
export XDG_CACHE_HOME="$cache_root/cache" HF_HOME="$cache_root/cache/hf"
export TMPDIR="$cache_root/tmp" MPLCONFIGDIR="$cache_root/cache/matplotlib"
export ALPASIM_NATIVE_CACHE_DIR="$cache_root/cache/nurec"
export PYTHONPATH="$task/code:$task/vendor/Qwen-Drive-1.0/src"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
