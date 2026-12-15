#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"
exec "$SUPER_PY" -B -u "$SUPER_TASK/code/dlc_train_autolabel_prefetch.py" "$@"
