#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
root_dir=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$root_dir"
out_dir=$1
shift
"${POOL_TASK_PYTHON:-/usr/local/bin/python3.12}" -B src/v2/contrast.py --dirs "$@" --output "$out_dir"
"${POOL_TASK_PYTHON:-/usr/local/bin/python3.12}" -B src/v2/ec.py --dirs "$@" --output "$out_dir"
