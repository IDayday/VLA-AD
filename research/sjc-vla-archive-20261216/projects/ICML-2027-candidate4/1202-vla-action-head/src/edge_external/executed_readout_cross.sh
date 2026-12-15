#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
candidate_py=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python
case "$1" in
  source|export|v1|v2|report)
    exec "$candidate_py" -Bu src/edge_external/executed_readout_cross.py "$1" ;;
  waymo)
    "$candidate_py" -Bu src/edge_external/executed_readout_cross_waymo.py infer
    team=/mnt/workspace/Alpamayo/1127-wod-e2e-adaptation
    revision=$(cat "$team/runtime/waymo-revision")
    export PYTHONPATH="$team/runtime/proto:$team/runtime/waymo-open-dataset-$revision/src"
    exec "$team/runtime/cpu/bin/python" -Bu src/edge_external/executed_readout_cross_waymo.py score ;;
  *) exit 2 ;;
esac
