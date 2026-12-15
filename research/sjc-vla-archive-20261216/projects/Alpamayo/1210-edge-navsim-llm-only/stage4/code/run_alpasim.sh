#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/environment.sh"
export ALPASIM_WORK_DIR="${ALPASIM_WORK_DIR:-$STAGE4/work/alpasim}"
source "$PROJECT/env.sh"
export XDG_CACHE_HOME="$STAGE4/work/cache" MPLCONFIGDIR="$STAGE4/work/cache/mpl" TMPDIR="$STAGE4/work/tmp"
export HF_HOME="$STAGE4/work/cache/hf" NUMBA_CACHE_DIR="$STAGE4/work/cache/numba"
cd "$STAGE4"
exec "$PY" -B "$HERE/alpasim_job.py" "$@"
