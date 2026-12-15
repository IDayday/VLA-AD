#!/usr/bin/env bash
set -euo pipefail
src_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
team=/mnt/workspace/Alpamayo/1127-wod-e2e-adaptation
revision=$(cat "$team/runtime/waymo-revision")
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
"$1" -Bu "$src_dir/proposal_ensemble_waymo_exact.py" infer
export PYTHONPATH="$team/runtime/proto:$team/runtime/waymo-open-dataset-$revision/src"
exec "$team/runtime/cpu/bin/python" -Bu "$src_dir/proposal_ensemble_waymo_exact.py" score
