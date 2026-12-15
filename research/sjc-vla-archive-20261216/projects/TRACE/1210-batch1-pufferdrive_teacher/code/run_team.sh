#!/usr/bin/env bash
set -euo pipefail
task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -n ${COMPUTE_POOL_NODE:-} && ${COMPUTE_POOL_NODE} != dlc1eyurd7t0qa1g-master-0 ]]; then
  printf '%s\n' "Unexpected worker for this phase: ${COMPUTE_POOL_NODE}" >&2
  exit 2
fi
team=/mnt/data/alpasim/0.197.0-ppu22/public/envs/alpasim-common
export LD_LIBRARY_PATH="$team/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ALPASIM_WORK_DIR="$task/output" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$task/output/ops/tmp"
exec "$team/bin/python" -B "$task/code/run_eval.py" "$@"
