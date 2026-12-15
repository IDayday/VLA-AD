#!/usr/bin/env bash
set -euo pipefail
mode=${1:-both}
python=${ONLINE_LEVELS_PYTHON:-python}
task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$task"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

train_arm() {
  local arm="$1"
  "$python" -u -B src/online_levels_16gate.py freeze --arm "$arm"
  "$python" -u -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=16 \
    src/online_levels_16gate.py train --arm "$arm"
}
case "$mode" in
  prepare|verify) exec "$python" -u -B src/online_levels_16gate.py "$mode" ;;
  joint-rank|head-rank) train_arm "$mode" ;;
  both)
    train_arm joint-rank
    train_arm head-rank
    exec "$python" -u -B src/online_levels_16gate.py verify ;;
  *) exit 2 ;;
esac
