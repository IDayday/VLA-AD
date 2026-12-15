#!/usr/bin/env bash
set -euo pipefail
stage=${1:?Specify gate or full}
arm=${2:?Specify joint-rank, head-rank, joint-single or head-single}
seed=${3:-1}
python=${ONLINE_LEVELS_PYTHON:-python}
task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$task"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
args=(--stage "$stage" --arm "$arm" --seed "$seed")
extra=()
if [[ "$seed" != 1 ]]; then
  extra=(--expansion-receipt "${ONLINE_LEVELS_EXPANSION:-runtime/lora_vlm_online_eval/gate-s1/complete.json}")
fi
"$python" -u -B src/online_levels_train.py freeze "${args[@]}" "${extra[@]}"
if [[ "$stage" == gate ]]; then
  exec "$python" -u -B src/online_levels_train.py train "${args[@]}"
fi
exec "$python" -u -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=16 src/online_levels_train.py train "${args[@]}"
