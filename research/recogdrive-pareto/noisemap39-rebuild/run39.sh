#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${R39_ENV:?provide the independent private R39 environment}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NAVSIM_EXP_ROOT="$OUT39/private/runtime/${HOSTNAME:-node}"
export PYTHONPATH="$here:$R39_SIM_DEPS:$R39_NAVSIM_SOURCE:$R39_NAVSIM_SOURCE/research/recogdrive-pareto/code/noisemap19:$R39_NAVSIM_SOURCE/research/recogdrive-pareto/noisemap33-replay:${PYTHONPATH:-}"
case "${1:-}" in
  states)
    export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
    exec python -Bu "$here/states39.py" --labels "$LABEL_ROOT" --bank "$BANK_ROOT" \
      --metrics "$R39_METRICS" --out "$OUT39" --workers 8
    ;;
  controls)
    export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
    export PYTHONPATH="$R39_EDGE_SOURCE/src:$PYTHONPATH"
    exec python -Bu "$here/controls39.py" --out "$OUT39" --bank "$BANK_ROOT" \
      --model "$R39_EDGE_MODEL" --metrics "$R39_METRICS" --observation-packs "$R39_OBSERVATION_PACKS" --workers 8
    ;;
  *) echo 'usage: R39_ENV=private-environment bash run39.sh states|controls' >&2; exit 2 ;;
esac
