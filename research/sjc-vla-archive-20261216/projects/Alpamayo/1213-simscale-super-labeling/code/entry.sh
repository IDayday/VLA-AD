#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ../..//LoopVLA/1207-batch2-super-navsim-labeling/code/environment.sh
export TMPDIR="$PWD/work/tmp" XDG_CACHE_HOME="$PWD/work/cache" HF_HOME="$PWD/work/cache/hf"
export MPLCONFIGDIR="$PWD/work/cache/mpl" HF_HUB_DISABLE_TELEMETRY=1
exec "$SUPER_PY" -B -u "code/$1.py" "${@:2}"
