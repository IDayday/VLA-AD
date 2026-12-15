STAGE5=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$STAGE5/../code/environment.sh"
export STAGE5 PY
export PYTHONPATH="$STAGE5/code:$PYTHONPATH"
export HF_HOME="$STAGE5/work/cache/hf" XDG_CACHE_HOME="$STAGE5/work/cache" MPLCONFIGDIR="$STAGE5/work/cache/mpl"
export NUMBA_CACHE_DIR="$STAGE5/work/cache/numba" TMPDIR="${STAGE5_NODE_TMPDIR:-$STAGE5/work/tmp}"
mkdir -p "$HF_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$TMPDIR"
