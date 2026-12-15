#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/../../../stage4/code/environment.sh"
export PYTHONPATH="$here/../../code:$here/../../../stage6/code:$here/../../../stage5/code:/mnt/workspace/compute-pool:$PYTHONPATH"
export HF_HUB_DISABLE_PROGRESS_BARS=1 SFT_BENCHMARK_VARIANT=plain
export TMPDIR
TMPDIR=$(mktemp -d /dev/shm/edge1210-e07-nh.XXXXXXXX)
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
# Legacy stage-two imports its own module named campaign.
cd "$STAGE4"
"$PY" -B -c 'import runpy,sys; path=sys.argv.pop(1); runpy.run_path(path, run_name="__main__")' "$here/campaign.py" "$@"
