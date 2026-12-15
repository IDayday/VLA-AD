#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
mode=${1:?entry mode required}
shift
case "$mode" in
    train) exec "$PY" -B "$STAGE6/code/node_stage6.py" "$@" ;;
    eval) exec "$PY" -B "$STAGE6/code/eval_stage6.py" "$@" ;;
    navhard) exec /usr/local/bin/python3 -B "$STAGE6/code/navhard_stage6.py" "$@" ;;
    *) exit 2 ;;
esac
