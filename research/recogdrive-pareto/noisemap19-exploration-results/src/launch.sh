#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
p=$(cd "$src/../.." && pwd)
export K="$p/noisemap19-followup" SLOT=B
: "${PILOT82:?}" "${RUN_ROOT:?}"
[[ $RUN_ROOT == /* && $RUN_ROOT != "$PILOT82" ]]
umask 077
export PYTHONPATH="$src:$p/noisemap19-exploration:$p/noisemap19-grpo-results/src:$p/noisemap19-grpo:$p/noisemap19-intent-results/src:$p/noisemap19-intent:$p/noisemap19-icml-results/src:$p/noisemap19-icml:$p/noisemap19-results/src:$K:$p/code/noisemap19:$p/code/b14:$p/code:${PYTHONPATH:-}"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PG_MICROBATCH=2 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
unset PYTHONOPTIMIZE
task=$1;shift
case "$task" in
pools|credit|coins|variance)
 n=16

 python -Bu -m torch.distributed.run --standalone --nproc_per_node="$n" --max_restarts=0 "$src/$task.py" "$@" ;;
*) python -Bu "$src/$task.py" "$@" ;;
esac
