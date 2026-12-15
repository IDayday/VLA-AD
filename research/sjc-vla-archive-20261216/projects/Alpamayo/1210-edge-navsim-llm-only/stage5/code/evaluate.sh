#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
mode=${1:?entry mode required}
shift
case "$mode" in
    train) exec "$PY" -B "$STAGE5/code/node_entry.py" "$@" ;;
    eval) exec "$PY" -B "$STAGE5/code/eval_stage5.py" "$@" ;;
    *) exit 2 ;;
esac
