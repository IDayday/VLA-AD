#!/bin/bash
set -eu
code=$(cd "$(dirname "$0")" && pwd)
source "$code/../../env.sh"
mkdir -p "$code/../work/cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$code/../work/cache" XDG_CACHE_HOME="$code/../work/cache" MPLCONFIGDIR="$code/../work/cache/mpl"
driver="$ALPAMAYO_ROOT/public/envs/alpamayo-drivers-ppu22/bin/python"
if [[ $2 == 1.5 ]]; then
    export PYTHONPATH="$ALPAMAYO_ROOT/public/tools/alpamayo1-5/src"
    exec "$ALPAMAYO_ROOT/bin/with-team-weights-readonly" "$driver" -B "$code/predict.py" "$@"
fi
export PYTHONPATH="$ALPAMAYO_ROOT/public/tools/alpamayo2-edge/src"
exec "$driver" -B "$code/predict.py" "$@"
