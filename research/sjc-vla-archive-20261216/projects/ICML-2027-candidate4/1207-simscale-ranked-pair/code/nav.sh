#!/usr/bin/env bash
set -euo pipefail
cd /mnt/workspace/ICML-2027-candidate4
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
exec python3 -Bu 1207-simscale-ranked-pair/code/native.py "$@"
