#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
project_executable=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python
mode="$1"
case "$mode" in
  menu) exec "$project_executable" -Bu src/edge_external/executed_readout_source.py all ;;
  train) exec "$project_executable" -Bu src/edge_external/executed_readout_training.py launch ;;
  export|v1|v2|source|source-v1|summary) exec "$project_executable" -Bu src/edge_external/executed_readout_evaluation.py "$mode" ;;
  waymo)
    "$project_executable" -Bu src/edge_external/executed_readout_waymo.py infer
    team=/mnt/workspace/Alpamayo/1127-wod-e2e-adaptation
    revision=$(cat "$team/runtime/waymo-revision")
    export PYTHONPATH="$team/runtime/proto:$team/runtime/waymo-open-dataset-$revision/src"
    exec "$team/runtime/cpu/bin/python" -Bu src/edge_external/executed_readout_waymo.py score ;;
  *) exit 2 ;;
esac
