#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python_path=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python
case "$1" in
  launch) exec "$python_path" -Bu src/edge_external/bc_g2_teacher_training.py launch ;;
  export)
    "$python_path" -Bu src/edge_external/bc_g2_teacher_evaluate.py export
    exec "$python_path" -Bu src/edge_external/bc_g2_teacher_evaluate.py bridge ;;
  v1|v2|stats|waymo) exec "$python_path" -Bu src/edge_external/bc_g2_teacher_evaluate.py "$1" ;;
  *) exit 2 ;;
esac
