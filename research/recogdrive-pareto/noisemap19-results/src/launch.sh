#!/usr/bin/env bash
# On a reserved node, using the existing CUDA-compatible PyTorch environment.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
export K="$(cd "$src/../../noisemap19-followup" && pwd)"
code="$(dirname "$K")/code"
: "${RUN_ROOT:?fresh private path}" "${NOISE_INPUT:?archived private shards}"
[[ $RUN_ROOT == /* && $NOISE_INPUT == /* && $RUN_ROOT != "$NOISE_INPUT" ]]
umask 077
mkdir -p "$RUN_ROOT"/{P1/P1.1,P2/P2.1,P2/P2.3/learn,P3/P3.1}
export PYTHONPATH="$src:$K:$code/noisemap19:$code/b14:$code:$code/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PG_MICROBATCH=2 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
unset PYTHONOPTIMIZE
export SLOT=B
case $1 in
audit) bash "$K/run.sh" audit; bash "$K/run.sh" test; python -B "$src/test_follow.py" ;;
smoke) for n in 2 32;do bash "$K/run.sh" check "$n";done
    for n in 2 32;do python -Bu "$src/smoke.py" --slot B --frames "$n" --out "$RUN_ROOT/P2/P2.1/smoke-B-$n";done ;;
events) python -Bu "$src/events.py" "${@:2}" ;;
cpu) shift; script=$1; shift; python -Bu "$src/$script.py" "$@" ;;
*) n=16; if [[ $* == 'adapt tiny' || $* == 'exercise tiny check' ]];then n=4;fi
    script=$1;shift
    python -Bu -m torch.distributed.run --standalone --nproc_per_node="$n" --max_restarts=0 "$src/$script.py" "$@" ;;
esac
