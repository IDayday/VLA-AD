#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$root/../1125-qwen_drive_integration/code/runtime.sh"
lib="$shared/1121-first-baselines/work/hugsim/runtime/syslibs/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec /usr/local/bin/python3.12 -B "$root/code/batch_hug.py" "$@"
