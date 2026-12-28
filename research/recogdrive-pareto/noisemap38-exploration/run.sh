#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
export G="$(cd ../../.. && pwd)" P="$(cd .. && pwd)"
export J="$P/noisemap27-intent-policy"
: "${OUT38:?new persistent private root}" "${P1:?existing R32 design root}" "${OUT36:?existing R36 private root}" "${OUT37:?existing R37 private root}"
export OUT38 OUT37 OUT36 P1 RUNTIME32 OUT32_A OUT32_B PROFILE34
OUT38=$(realpath -m -- "$OUT38")
OUT36=$(realpath -m -- "$OUT36")
OUT37=$(realpath -m -- "$OUT37")
if [[ "$OUT38" != /* || "$OUT38" == / ]]; then exit 2; fi
for parent in "$G" "$OUT37" "$OUT36" "${RUNTIME32:-}" "${OUT32_A:-}" "${OUT32_B:-}" "${OUT33:-}" "${OUT34:-}" "${OUT35:-}" "$P1"; do
  if [[ -n "$parent" && ( "$OUT38/" == "${parent%/}/"* || "$parent/" == "${OUT38%/}/"* ) ]]; then
    echo 'Use isolated R38 storage' >&2
    exit 2
  fi
done
unset OUT33 PYTHONOPTIMIZE R32_PROFILE
export PYTHONPATH="${R36_DEP:+$R36_DEP:}${PYTHONPATH:-}"
source "$P/noisemap27-intent-results/code/live-env.sh"
export PYTHONPATH="$PWD:$P/noisemap37-recovery:$P/noisemap36-boundary:$P/noisemap34-retention:$P/noisemap33-replay:$P/noisemap32-dial:$P/noisemap28-research:$PYTHONPATH"
export R32_TASK=train HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NAVSIM_DEVKIT_ROOT="$G" NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NAVSIM_EXP_ROOT="$OUT38/private/runtime/${HOSTNAME:-node}/$$"
export D0_CKPT="${D0_CKPT:-$P1/sota/D0-19/epoch200-step133000-full.ckpt}"
export TRITON_CACHE_DIR="$NAVSIM_EXP_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$NAVSIM_EXP_ROOT/inductor"
mkdir -p "$OUT38/private" "$OUT38/public"
case "$1" in
  cpu|status) export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ;;
  device|frozen|online) ;; # One device per process, use the scheduler's original mask.
  *) echo 'bash run.sh cpu|device|frozen|online|status [--workers 4] [--microbatch 4]' >&2; exit 2 ;;
esac
gc="$P/noisemap20-stage2/grpo/code"
export PYTHONPATH="$gc/pilot:$gc:$P/noisemap20-stage2/p2-learning/code:$P/noisemap20-mf-online/code:$P/noisemap19-intent-v2:$PYTHONPATH"
exec python -Bu queue38.py "$@"
