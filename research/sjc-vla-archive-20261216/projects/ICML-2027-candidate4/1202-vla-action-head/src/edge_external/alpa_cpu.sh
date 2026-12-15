#!/usr/bin/env bash
set -euo pipefail
script=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
common=/mnt/workspace/Alpamayo/public/envs/alpasim-common
entry="$1"
shift
case "$entry" in alpa_accept_rpc.py|alpa_extended_report.py) ;; *) exit 2 ;; esac
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH="$common/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$common/bin/python" -B "$script/$entry" "$@"
