#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
action=$1
shift
case "$action" in
  assemble) entry=clean_actor_data.py ;;
  grid) entry=clean_actor_grid.py ;;
  score) entry=clean_actor_score.py ;;
  *) echo "Expected assemble, grid or score" >&2; exit 2 ;;
esac
exec "${CLEAN_ACTOR_PYTHON:-python}" -u -B "$here/$entry" "$@"
