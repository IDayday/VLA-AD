#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$1" in
  pack) exec python3 -Bu "$here/fit.py" pack full ;;
  fit)
    python3 -Bu "$here/fit.py" grid full
    python3 -Bu "$here/fit.py" assets full
    exec python3 -Bu "$here/native.py" prepare --mode synthetic --assets "$here/../inputs/synthetic-expanded-assets.json"
    ;;
  *) exit 64 ;;
esac
