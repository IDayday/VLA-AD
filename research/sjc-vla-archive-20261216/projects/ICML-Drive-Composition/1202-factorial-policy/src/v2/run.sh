#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd -- "$(dirname -- "$0")"
exec "${POOL_TASK_PYTHON:-/usr/local/bin/python3.12}" -B score.py "$@"
