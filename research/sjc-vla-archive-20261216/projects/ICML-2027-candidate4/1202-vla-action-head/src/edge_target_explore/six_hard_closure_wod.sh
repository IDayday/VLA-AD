#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
team=/mnt/workspace/Alpamayo/1127-wod-e2e-adaptation
revision=$(cat "$team/runtime/waymo-revision")
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$1" -Bu "$src/six_hard_closure_wod.py" replay
export PYTHONPATH="$team/runtime/proto:$team/runtime/waymo-open-dataset-$revision/src"
exec "$team/runtime/cpu/bin/python" -Bu "$src/six_hard_closure_wod.py" pair
