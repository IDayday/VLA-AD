#!/usr/bin/env bash
set -euo pipefail

edge_hugsim_src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
edge_hugsim_gl=/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/syslibs/usr/lib/x86_64-linux-gnu
export LD_LIBRARY_PATH="$edge_hugsim_gl${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "${EDGE_HUGSIM_PYTHON:-python3}" -u -B "$edge_hugsim_src/run.py" "$@"
