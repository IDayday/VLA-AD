#!/bin/bash
set -eu
pkg=$(cd "$(dirname "$0")" && pwd)
source "$pkg/../env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$pkg/work/cache" XDG_CACHE_HOME="$pkg/work/cache" MPLCONFIGDIR="$pkg/work/cache/mpl"
model=${1:-}
prefix=()
if [[ $model == 1.5 ]]; then
    export PYTHONPATH="$ALPAMAYO_ROOT/public/tools/alpamayo1-5/src"
    prefix=(bash "$pkg/code/cfg_compat.sh" "$ALPAMAYO_ROOT/bin/with-team-weights-readonly")
else
    export PYTHONPATH="$ALPAMAYO_ROOT/public/tools/alpamayo2-edge/src"
fi
exec "${prefix[@]}" "$ALPAMAYO_ROOT/public/envs/alpamayo-drivers-ppu22/bin/python" -B "$pkg/code/policy.py" "$@"
