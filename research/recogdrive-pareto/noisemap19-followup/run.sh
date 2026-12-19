#!/usr/bin/env bash
# Execute from any directory. Only 'pilot' allocates a device.
set -euo pipefail
kit="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 PYTHONHASHSEED=0 PG_MICROBATCH=2
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 NUPLAN_MAP_VERSION=nuplan-maps-v1.0
mode=${1:-audit}
slot=${SLOT:-B}
case "$mode" in
  audit) exec python -B "$kit/audit.py" ;;
  test) exec python -B "$kit/test_followup.py" -v ;;
  check) exec python -B "$kit/pilot.py" --check --slot "$slot" --frames "${2:-32}" ;;
  pilot)
    : "${RUN_ROOT:?Set an absolute private output root outside the checkout}"
    [[ "$RUN_ROOT" == /* ]] || { echo 'RUN_ROOT must be absolute' >&2; exit 2; }
    frames=${2:-2}
    [[ "$slot" =~ ^[AB]$ && "$frames" =~ ^(2|32)$ ]] || exit 2
    out="$RUN_ROOT/P2/P2.1/smoke-${slot}-${frames}"
    [[ ! -e "$out" ]] || { echo 'Output exists. Select a fresh RUN_ROOT.' >&2; exit 2; }
    umask 077
    python -B "$kit/audit.py" >/dev/null
    python -B "$kit/test_followup.py"
    exec python -Bu "$kit/pilot.py" --slot "$slot" --frames "$frames" --out "$out" ;;
  *) echo "Usage: bash run.sh {audit|test|check [2|32]|pilot [2|32]}" >&2; exit 2 ;;
esac
