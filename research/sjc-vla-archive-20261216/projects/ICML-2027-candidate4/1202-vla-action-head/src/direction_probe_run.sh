#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
op=${1:?expected prepare, score or summarize}
shift
case "$op" in
  prepare) exec "${DIRECTION_PROBE_PYTHON:-python3}" -B "$src/direction_probe.py" "$@" ;;
  score|summarize) exec "${DIRECTION_PROBE_PYTHON:-python3}" -B "$src/direction_probe_score.py" "$op" "$@" ;;
  *) printf 'Expected prepare, score or summarize.\n' >&2; exit 2 ;;
esac
