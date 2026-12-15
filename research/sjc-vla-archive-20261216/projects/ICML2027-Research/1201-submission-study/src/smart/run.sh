#!/usr/bin/env bash
set -euo pipefail

study=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export NUPLAN_DATA_STORE=local
if [[ ${SMART_DEVICE:-cpu} == cpu ]]; then
  export CUDA_VISIBLE_DEVICES=''
elif [[ ${SMART_DEVICE} == cuda ]]; then
  : "${CUDA_VISIBLE_DEVICES:?Provide the authorized single device}"
else
  printf 'Unknown SMART_DEVICE %s\n' "$SMART_DEVICE" >&2
  exit 2
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SMART_ROOT="$study/env/upstream/SMART"
export XDG_CACHE_HOME="$study/env/smart-cache"
export MPLCONFIGDIR="$study/env/smart-cache/matplotlib"
export TMPDIR="$study/env/smart-cache/tmp"
export PYTHONPATH="$study/env/smart-proto:$study/env/smart-metrics:$study/env/smart-deps:$SMART_ROOT:$study/env/engine-deps:$study/env/engine-nuplan:$study/src"
mkdir -p -- "$TMPDIR" "$MPLCONFIGDIR"
exec python -B "$@"
