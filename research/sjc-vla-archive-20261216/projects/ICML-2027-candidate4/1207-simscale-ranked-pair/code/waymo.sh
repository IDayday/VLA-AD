#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
team=/mnt/workspace/Alpamayo/1127-wod-e2e-adaptation
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "$1" == infer ]]; then
  py=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python
else
  revision=$(cat "$team/runtime/waymo-revision")
  export PYTHONPATH="$team/runtime/proto:$team/runtime/waymo-open-dataset-$revision/src"
  py="$team/runtime/cpu/bin/python"
fi
exec "$py" -Bu "$here/waymo.py" "$@"
