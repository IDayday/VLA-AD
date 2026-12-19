#!/usr/bin/env bash
# One stateful simulator and planner per process and device, no shared generators.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD:$PYTHONPATH" SLOT=B PG_MICROBATCH=2 INTENT_CACHE_ROWS=1350
unset PYTHONOPTIMIZE
umask 077
task=$1
shift
pids=()
for i in $(seq 0 "${EXTRA_LAST:-7}");do
    d="$WORK/$task-$i"
    if [[ "$task" = candidate && "${1:-}" = dry ]];then d="$WORK/dry";fi
    if [ -e "$d/run.json" ]; then continue;fi
    test ! -e "$d"
    export RUN_ROOT="$d" CUDA_VISIBLE_DEVICES=$i
    python -Bu "$here/$task.py" "$i" "$@" >"$d.log" 2>&1 &
    pids+=("$!")
done
code=0
for pid in "${pids[@]}";do wait "$pid" || code=1;done
exit "$code"
