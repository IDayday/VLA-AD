STAGE4=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$STAGE4/../stage2/code/environment.sh"
export STAGE4
export PYTHONPATH="$STAGE4/code:$PYTHONPATH"
export HF_HOME="$STAGE4/work/cache/hf" XDG_CACHE_HOME="$STAGE4/work/cache" MPLCONFIGDIR="$STAGE4/work/cache/mpl"
export NUMBA_CACHE_DIR="$STAGE4/work/cache/numba" TMPDIR="$STAGE4/work/tmp"
mkdir -p "$HF_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$TMPDIR"
