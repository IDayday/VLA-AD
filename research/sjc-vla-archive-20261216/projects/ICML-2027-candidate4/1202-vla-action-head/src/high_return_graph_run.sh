#!/usr/bin/env bash
set -euo pipefail
task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:?Specify full or smoke}
workers=${2:-4}
python=${C4_GRAPH_PYTHON:-python3}
cd -- "$task"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
"$python" -B src/high_return_graph.py prepare --mode "$mode"
"$python" -B src/high_return_graph.py predict --mode "$mode" --half A &
p0=$!
"$python" -B src/high_return_graph.py predict --mode "$mode" --half B &
p1=$!
rc0=0
rc1=0
wait "$p0" || rc0=$?
wait "$p1" || rc1=$?
if (( rc0 || rc1 )); then
  printf 'Blind predictors exited A=%s B=%s\n' "$rc0" "$rc1" >&2
  exit 1
fi
"$python" -B src/high_return_graph.py reveal --mode "$mode" --workers "$workers"
