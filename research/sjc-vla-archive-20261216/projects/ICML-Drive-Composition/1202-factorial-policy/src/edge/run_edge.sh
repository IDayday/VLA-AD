#!/usr/bin/env bash
set -euo pipefail

local_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
package=$(cd -- "$local_dir/../.." && pwd)
upstream=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining
source "$upstream/selection/code/env.sh"
python=/mnt/workspace/Alpamayo/public/envs/alpamayo-drivers-ppu22/bin/python

cache="$package/results/edge/runtime-cache"
mkdir -p "$cache"
export HF_HOME="$cache/hf" XDG_CACHE_HOME="$cache" MPLCONFIGDIR="$cache/matplotlib"
export TMPDIR="$cache" PYTHONNOUSERSITE=1 PYTHONPATH="$cache/python-overlay:$PYTHONPATH"
exec "$python" -B "$local_dir/predict_pair.py" "$@"
