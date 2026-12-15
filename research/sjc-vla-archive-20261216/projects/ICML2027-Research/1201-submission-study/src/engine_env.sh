#!/usr/bin/env bash
set -euo pipefail
engine_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$engine_root/env/engine-deps:$engine_root/env/engine-nuplan"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="$engine_root/tmp/engine-cache" MPLCONFIGDIR="$engine_root/tmp/engine-cache"
export NUPLAN_DATA_STORE=local CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -B "$@"
