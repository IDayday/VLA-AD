#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/sft_environment.sh"
export PYTHONPATH="$SUPER_TASK/work/alpamayo2/src:$PYTHONPATH"
exec "$SUPER_PY" -B -u "$SUPER_TASK/code/sft_eval_recovered.py" "$@"
