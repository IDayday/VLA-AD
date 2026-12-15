#!/usr/bin/env bash
set -euo pipefail
task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
alpa=/mnt/workspace/Alpamayo/1121-first-baselines
driver="$alpa/work/recogdrive/env/bin/python"
run=$(dirname -- "$2")
export PYTHONPATH="$task/cache/zero_alpa-driver-overlay:$alpa/recogdrive:$alpa/recogdrive/vendor:$task/src"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 _CHECK_PEFT=0
export PYGAME_HIDE_SUPPORT_PROMPT=1 TORCH_COMPILE_DISABLE=1
export HF_HOME="$run/cache/hf" HF_MODULES_CACHE="$run/cache/hf/modules"
export XDG_CACHE_HOME="$run/cache/xdg" TMPDIR="$run/cache/tmp" TORCH_HOME="$run/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$run/cache/inductor" TRITON_CACHE_DIR="$run/cache/triton"
mkdir -p "$HF_MODULES_CACHE" "$XDG_CACHE_HOME" "$TMPDIR" "$TORCH_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
cd "$run"
exec "$driver" -B "$task/src/zero_alpa_actor.py" "$@"
