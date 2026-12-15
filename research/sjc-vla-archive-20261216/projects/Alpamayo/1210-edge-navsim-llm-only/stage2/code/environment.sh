STAGE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$STAGE/../code/environment.sh"
export STAGE
export PYTHONPATH="$STAGE/code:$PYTHONPATH"
export HF_HOME="$STAGE/work/cache/hf" XDG_CACHE_HOME="$STAGE/work/cache" MPLCONFIGDIR="$STAGE/work/cache/mpl"
export NUMBA_CACHE_DIR="$STAGE/work/cache/numba" TMPDIR="$STAGE/work/tmp"
mkdir -p "$HF_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$TMPDIR"
