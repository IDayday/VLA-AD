#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
export G="$(cd ../../.. && pwd)" P="$(cd .. && pwd)"
export J="$P/noisemap27-intent-policy"
: "${OUT34:?set an isolated absolute private output root}"
# CPU registration, source availability and export do not require a model mount.
# The dispatcher binds each arm independently, as soon as its inputs are supplied.
case "$1" in
  queue|export|prepare|cf) ;;
  *) : "${P1:?existing D0 design path}" ;;
esac
export OUT34 P1 RUNTIME32 OUT32_A OUT32_B
# Job-local runtime. Never set the old OUTPUT variables as destinations.
if [[ "$OUT34" != /* || "$OUT34" = / ]]; then
  echo 'set OUT34 to a separate absolute private directory' >&2
  exit 2
fi
for parent in "$G" "${OUT32_A:-}" "${OUT32_B:-}" "${RUNTIME32:-}" "${OUT33:-}" "$P1"; do
  if [[ -n "$parent" && "$OUT34/" == "${parent%/}/"* ]]; then
    echo 'OUT34 overlaps an input root' >&2
    exit 2
  fi
done
unset OUT33

export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${PYTHONPATH:-}"
action="$1"
shift
# Use the same live inference environment as R32/R33; no old queues or publishers.
source "$P/noisemap27-intent-results/code/live-env.sh"
export PYTHONPATH="$PWD:$P/noisemap33-replay:$P/noisemap32-dial:$P/noisemap28-research:$PYTHONPATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export NAVSIM_DEVKIT_ROOT="$G" NUPLAN_MAP_VERSION=nuplan-maps-v1.0
if [[ -n "${P1:-}" ]]; then
  export D0_CKPT="${D0_CKPT:-$P1/sota/D0-19/epoch200-step133000-full.ckpt}"
fi
export NAVSIM_EXP_ROOT="$OUT34/private/runtime/$HOSTNAME/$$"
export TRITON_CACHE_DIR="$NAVSIM_EXP_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$NAVSIM_EXP_ROOT/inductor"
unset PYTHONOPTIMIZE R32_PROFILE
export R32_TASK=eval
case "$action" in
  export|join|prepare|merge|inputs) export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ;;
esac
case "$action" in
  train|reference|grad)
    export R32_TASK=train
    if [[ -n "${PROFILE34:-}" ]]; then export R32_PROFILE="$PROFILE34"; fi
    GC="$P/noisemap20-stage2/grpo/code"
    export PYTHONPATH="$GC/pilot:$GC:$P/noisemap20-stage2/p2-learning/code:$P/noisemap20-mf-online/code:$P/noisemap19-intent-v2:$PYTHONPATH"
    ;;
esac
case "$action" in
  queue) exec python -Bu queue34.py "$@" ;;
  export) exec python -Bu export34.py "$@" ;;
  reference) exec python -Bu reference34.py "$@" ;;
  inputs) exec python -Bu reference34.py --prepare "$@" ;;
  merge) exec python -Bu reference34.py --merge "$@" ;;
  grad) exec python -Bu grad34.py "$@" ;;
  probe|join) exec python -Bu probe34.py "$@" ;;
  prepare) exec python -Bu counterfactual34.py --prepare --out "$OUT34" "$@" ;;
  cf) exec python -Bu counterfactual34.py --out "$OUT34" "$@" ;;
  eval) exec python -Bu "$P/noisemap32-dial/eval32.py" "$@" ;;
  train) exec torchrun --standalone --nnodes=1 --nproc_per_node="${GPUS:-1}" train34.py "$@" ;;
  *) echo 'usage: bash run.sh queue|reference|merge|grad|probe|join|prepare|cf|train|eval|export ...' >&2; exit 2 ;;
esac
