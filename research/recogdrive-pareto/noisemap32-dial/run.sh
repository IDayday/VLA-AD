#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
export G="${G:-$(cd ../../.. && pwd)}"
export P="$G/research/recogdrive-pareto"
export J="$P/noisemap27-intent-policy"
export PYTHONPATH="${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
source "$P/noisemap27-intent-results/code/live-env.sh"
export PYTHONPATH="$PWD:$P/noisemap28-research:$PYTHONPATH"
stage="$1"
shift
export R32_TASK="$stage"
case "$stage" in
  all) exec python -Bu queue32.py "$@" ;;
  cache) exec python -Bu cache32.py "$@" ;;
  eval) exec python -Bu eval32.py "$@" ;;
  emit) exec python -Bu emit32.py "$@" ;;
  train)
    export D0_CKPT="${D0_CKPT:-$P1/sota/D0-19/epoch200-step133000-full.ckpt}"
    GC="$P/noisemap20-stage2/grpo/code"
    export PYTHONPATH="$GC/pilot:$GC:$P/noisemap20-stage2/p2-learning/code:$P/noisemap20-mf-online/code:$P/noisemap19-intent-v2:$PYTHONPATH"
    exec torchrun --standalone --nnodes=1 --nproc_per_node="${GPUS:-1}" train32.py "$@"
    ;;
  *) echo "usage: bash run.sh {all|train|cache|eval|emit} ..." >&2; exit 2 ;;
esac
