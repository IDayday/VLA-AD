STAGE6=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$STAGE6/../stage5/code/environment.sh"
export STAGE6
export PYTHONPATH="$STAGE6/code:$STAGE6/../stage4/code:$STAGE6/../stage2/code:$PYTHONPATH"
export HF_HOME="$STAGE6/work/cache/hf" XDG_CACHE_HOME="$STAGE6/work/cache"
export MPLCONFIGDIR="$STAGE6/work/cache/mpl" NUMBA_CACHE_DIR="$STAGE6/work/cache/numba"
export TMPDIR="${STAGE5_NODE_TMPDIR:-$STAGE6/work/tmp}"
mkdir -p "$HF_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$TMPDIR"
