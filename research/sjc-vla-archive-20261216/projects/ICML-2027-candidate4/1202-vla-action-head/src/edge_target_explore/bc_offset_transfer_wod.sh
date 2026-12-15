#!/usr/bin/env bash
set -euo pipefail
src_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
team_dir=/mnt/workspace/Alpamayo/1127-wod-e2e-adaptation
revision=$(cat "$team_dir/runtime/waymo-revision")
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$1" -Bu "$src_dir/bc_offset_transfer_wod.py" replay
export PYTHONPATH="$team_dir/runtime/proto:$team_dir/runtime/waymo-open-dataset-$revision/src"
exec "$team_dir/runtime/cpu/bin/python" -Bu "$src_dir/bc_offset_transfer_wod.py" pair
