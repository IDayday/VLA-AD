#!/usr/bin/env bash
set -euo pipefail
program_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
team_dir=/mnt/workspace/Alpamayo/1127-wod-e2e-adaptation
revision=$(cat "$team_dir/runtime/waymo-revision")
export PYTHONPATH="$team_dir/runtime/proto:$team_dir/runtime/waymo-open-dataset-$revision/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$team_dir/runtime/cpu/bin/python" -Bu "$program_dir/human_a_v1_hug_waymo_pair.py"
