#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source ../env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD/work/cache" XDG_CACHE_HOME="$PWD/work/cache" MPLCONFIGDIR="$PWD/work/cache/mpl"
interp="$ALPAMAYO_ROOT/public/envs/alpamayo-drivers-ppu22/bin/python"
if [[ $3 == 1.5 ]]; then
    export PYTHONPATH="$ALPAMAYO_ROOT/public/tools/alpamayo1-5/src"
    exec ../bin/with-team-weights-readonly "$interp" -B code/probe.py "$@"
fi
export PYTHONPATH="$ALPAMAYO_ROOT/public/tools/alpamayo2-edge/src"
exec "$interp" -B code/probe.py "$@"
