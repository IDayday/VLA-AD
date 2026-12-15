#!/usr/bin/env bash
set -euo pipefail
common=/mnt/workspace/Alpamayo/public/envs/alpasim-common
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH="$common/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$common/bin/python" -B src/alpasim_audit.py --batches \
 runtime/alpasim-final875-shard00 runtime/alpasim-final875-shard01 \
 runtime/alpasim-final875-shard02 runtime/alpasim-final875-shard03 \
 --output records/alpasim-final875-acceptance
