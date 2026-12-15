#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python_path=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python
"$python_path" -Bu src/edge_external/causal_interpolation_audit.py collect
"$python_path" -Bu src/edge_external/causal_interpolation_audit.py feasibility
exec "$python_path" -Bu src/edge_external/causal_interpolation_audit.py design
