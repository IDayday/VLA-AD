TASK=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BATCH4="$(dirname "$TASK")/1127-batch4-edge-navsim-posttraining"
source "$BATCH4/selection/code/env.sh"
export TASK BATCH4 PY
TASK=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$TASK/code:$PYTHONPATH"
export HF_HOME="$TASK/work/cache/hf" XDG_CACHE_HOME="$TASK/work/cache" MPLCONFIGDIR="$TASK/work/cache/mpl"
export NUMBA_CACHE_DIR="$TASK/work/cache/numba" HYDRA_FULL_ERROR=1
export TMPDIR="$TASK/work/tmp"
mkdir -p "$HF_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$TMPDIR"
