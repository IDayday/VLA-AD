#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
stage7=$(cd "$here/../.." && pwd)
task=$(cd "$stage7/.." && pwd)

if [[ $2 == navhard ]]; then
    source "$task/stage4/code/environment.sh"
    export PYTHONPATH="$stage7/code:$task/stage6/code:$task/stage5/code:/mnt/workspace/compute-pool:$PYTHONPATH"
    export SFT_BENCHMARK_VARIANT=plain
    cd "$STAGE4"
else
    source "$stage7/code/environment.sh"
    export PYTHONPATH="$stage7/extension:$stage7/loss:$PYTHONPATH"
fi

export PYTHONPATH="$here/../e07-three-seeds:$PYTHONPATH"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TMPDIR
TMPDIR=$(mktemp -d /dev/shm/edge1210-e07-search.XXXXXXXX)
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
"$PY" -B -c 'import runpy,sys; runpy.run_path(sys.argv.pop(1),run_name="__main__")' "$here/seed_job.py" "$@"
