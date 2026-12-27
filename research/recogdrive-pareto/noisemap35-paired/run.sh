#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
export G="$(cd ../../.. && pwd)" P="$(cd .. && pwd)"
export J="$P/noisemap27-intent-policy"
: "${OUT35:?new persistent private root}" "${OUT34:?existing R34 private root}" "${P1:?existing R32 design root}"
export OUT35 OUT34 P1 RUNTIME32 OUT32_A OUT32_B PROFILE34
if [[ "$OUT35" != /* || "$OUT35" == / ]]; then exit 2; fi
for parent in "$G" "${RUNTIME32:-}" "${OUT32_A:-}" "${OUT32_B:-}" "${OUT33:-}" "$OUT34" "$P1"; do
  if [[ -n "$parent" && ( "$OUT35/" == "${parent%/}/"* || "$parent/" == "${OUT35%/}/"* ) ]]; then
    echo 'Use isolated R35 storage' >&2
    exit 2
  fi
done
unset OUT33 PYTHONOPTIMIZE R32_PROFILE
export PYTHONPATH="${PYTHONPATH:-}"
source "$P/noisemap27-intent-results/code/live-env.sh"
export PYTHONPATH="$PWD:$P/noisemap34-retention:$P/noisemap33-replay:$P/noisemap32-dial:$P/noisemap28-research:$PYTHONPATH"
export R32_TASK=eval HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NAVSIM_DEVKIT_ROOT="$G" NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NAVSIM_EXP_ROOT="$OUT35/private/runtime/${HOSTNAME:-node}/$$"
export D0_CKPT="${D0_CKPT:-$P1/sota/D0-19/epoch200-step133000-full.ckpt}"
export TRITON_CACHE_DIR="$NAVSIM_EXP_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$NAVSIM_EXP_ROOT/inductor"
mkdir -p "$OUT35/private" "$OUT35/public"
case "$1" in
  cpu|late) export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ;;
  device) ;; # One device per process, use the scheduler's original mask.
  *) echo 'bash run.sh cpu|device|late [--follow] [--workers 2]' >&2; exit 2 ;;
esac
exec python -Bu queue35.py "$@"
