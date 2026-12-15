#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export WE_WORK=$PWD/work/converter/$1
mkdir -p "$WE_WORK"
r="$PWD/stage"
export WE_ASSETS="$(python3 -B -c 'import json;print(json.load(open("receipts/staging.json"))["root"])')/data/sim_engine/assets"
export WORLDENGINE_ROOT=$r PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$WE_WORK/tmp" XDG_CACHE_HOME="$WE_WORK/cache" MPLCONFIGDIR="$WE_WORK/mpl" NUMBA_CACHE_DIR="$WE_WORK/numba"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
export NUPLAN_MAPS_ROOT=$r/data/raw/nuplan/dataset/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export PYTHONPATH="$r/runtime/deps:$r/runtime/common:$r/runtime/geometry:$r/runtime/native:$r/source/projects/SimEngine:$r/runtime/navsim2:$r/tools"
exec /usr/local/bin/python3 -s -u -B code/build_part.py "$@"
