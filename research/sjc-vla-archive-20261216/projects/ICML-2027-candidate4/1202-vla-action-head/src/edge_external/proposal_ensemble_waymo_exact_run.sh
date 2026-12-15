#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
team=/mnt/workspace/Alpamayo/1127-wod-e2e-adaptation
candidate_py=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python
"$candidate_py" -Bu src/edge_external/proposal_ensemble_waymo_exact.py infer
revision=$(cat "$team/runtime/waymo-revision")
export PYTHONPATH="$team/runtime/proto:$team/runtime/waymo-open-dataset-$revision/src"
exec "$team/runtime/cpu/bin/python" -Bu src/edge_external/proposal_ensemble_waymo_exact.py score
