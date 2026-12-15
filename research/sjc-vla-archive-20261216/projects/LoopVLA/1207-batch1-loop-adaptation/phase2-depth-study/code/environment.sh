LOOP_TASK=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
UPSTREAM=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining
source "$UPSTREAM/selection/code/env.sh"
export PYTHONPATH="$LOOP_TASK/code:$LOOP_TASK/../code:$PYTHONPATH"
export HF_HOME="$LOOP_TASK/work/cache/hf" XDG_CACHE_HOME="$LOOP_TASK/work/cache" MPLCONFIGDIR="$LOOP_TASK/work/cache/mpl"
export LOOP_TASK UPSTREAM
