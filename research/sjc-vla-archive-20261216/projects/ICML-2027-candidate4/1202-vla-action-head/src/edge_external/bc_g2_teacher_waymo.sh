#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
team=/mnt/workspace/Alpamayo/1127-wod-e2e-adaptation
sft_python=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python
revision=$(cat "$team/runtime/waymo-revision")
"$sft_python" -Bu src/edge_external/bc_g2_teacher_waymo.py infer
export PYTHONPATH="$team/runtime/proto:$team/runtime/waymo-open-dataset-$revision/src"
exec "$team/runtime/cpu/bin/python" -Bu src/edge_external/bc_g2_teacher_waymo.py score
