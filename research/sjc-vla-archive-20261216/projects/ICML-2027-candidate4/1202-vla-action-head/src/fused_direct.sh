#!/usr/bin/env bash
set -euo pipefail
dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
py="${FUSED_DIRECT_PYTHON:-python}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
case "${1:-}" in
  gate) shift; exec "$py" -u -B "$dir/fused_direct_gate.py" "$@" ;;
  train) shift; exec "$py" -u -B "$dir/fused_direct_train.py" "$@" ;;
  grid) shift; exec "$py" -u -B "$dir/fused_direct_grid.py" "$@" ;;
  *) echo "Usage: $0 gate|train|grid [arguments]" >&2; exit 2 ;;
esac
