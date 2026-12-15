#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
stage7=$(cd "$here/../.." && pwd)
task=$(cd "$stage7/.." && pwd)
source "$task/stage4/code/environment.sh"
export PYTHONPATH="$here/../e07-three-seeds:$stage7/code:$task/stage6/code:$task/stage5/code:/mnt/workspace/compute-pool:$PYTHONPATH"
export SFT_BENCHMARK_VARIANT=plain HF_HUB_DISABLE_PROGRESS_BARS=1
export TMPDIR
TMPDIR=$(mktemp -d /dev/shm/edge1210-e07-1125.XXXXXXXX)
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
cd "$STAGE4"
# Keep the adapter directory out of sys.path so the legacy evaluate import resolves normally.
"$PY" -B -c 'import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name="__main__")' "$here/evaluate.py" "$@" navhard
