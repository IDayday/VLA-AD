stage7=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$stage7/../code/environment.sh"
export PYTHONPATH="$stage7/code:$stage7/../stage5/code:/mnt/workspace/compute-pool:$PYTHONPATH"
export HF_HOME="$stage7/work/cache/hf" XDG_CACHE_HOME="$stage7/work/cache"
export MPLCONFIGDIR="$stage7/work/cache/mpl" NUMBA_CACHE_DIR="$stage7/work/cache/numba"
export TMPDIR="$stage7/work/tmp"
mkdir -p "$HF_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$TMPDIR"
