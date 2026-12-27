#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
export G="${R33_BASE:-$(cd ../../.. && pwd)}"
export P="$G/research/recogdrive-pareto" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${PYTHONPATH:-}"
: "${OUT33:?private absolute output outside R32 and the checkout}"
: "${P1:?existing P1 design path}"
if [[ -z "${RUNTIME32:-}" ]]; then
  : "${OUT32_A:?existing node a root}" "${OUT32_B:?existing node b root}"
  export OUT32_A OUT32_B
fi
export RUNTIME32 OUT33 P1
case "$1" in
  cache|packet)
    export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
    ;;
  device)
    : "${R33_EXCLUSIVE:?set 1 only inside a dedicated allocation outside R32}"
    : "${CUDA_VISIBLE_DEVICES:?one R33-only device required}"
    export J="$P/noisemap27-intent-policy"
    source "$P/noisemap27-intent-results/code/live-env.sh"
    export PYTHONPATH="$PWD:$P/noisemap32-dial:$P/noisemap28-research:$PYTHONPATH"
    export NAVSIM_DEVKIT_ROOT="$G" R32_TASK=eval HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 NUPLAN_MAP_VERSION=nuplan-maps-v1.0
    unset R32_PROFILE PYTHONOPTIMIZE
    # Only use R32 input locations; writes are scoped to the R33 allocation.
    export NAVSIM_EXP_ROOT="$OUT33/private/runtime/$HOSTNAME/$$/navsim"
    export TRITON_CACHE_DIR="$NAVSIM_EXP_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$NAVSIM_EXP_ROOT/inductor"
    ;;
  *) echo 'bash run.sh cache|device|packet [--follow] [--name ID] [--epochs 5 10 15 20]' >&2; exit 2;;
esac
exec nice -n 15 python -Bu jobs.py "$@"
