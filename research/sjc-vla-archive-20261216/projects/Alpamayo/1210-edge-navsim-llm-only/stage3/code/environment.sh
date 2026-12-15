STAGE3=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$STAGE3/../stage2/code/environment.sh"
export STAGE3
export PYTHONPATH="$STAGE3/code:$PYTHONPATH"
export HF_HOME="$STAGE3/work/cache/hf" XDG_CACHE_HOME="$STAGE3/work/cache" MPLCONFIGDIR="$STAGE3/work/cache/mpl"
export NUMBA_CACHE_DIR="$STAGE3/work/cache/numba" TMPDIR="$STAGE3/work/tmp"
mkdir -p "$HF_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$TMPDIR"
