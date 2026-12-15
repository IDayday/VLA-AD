#!/bin/bash
set -eu
src=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$src/runtime"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_CACHE="$ALPAMAYO_ROOT/public/models/hf/hub"
export TMPDIR="$EDGE_CACHE" XDG_CACHE_HOME="$EDGE_CACHE" MPLCONFIGDIR="$EDGE_CACHE/mpl"
mkdir -p "$EDGE_CACHE"
exec "$ALPAMAYO_ROOT/public/envs/alpamayo-drivers-ppu22/bin/python" -B "$src/infer_edge.py" "$@"
