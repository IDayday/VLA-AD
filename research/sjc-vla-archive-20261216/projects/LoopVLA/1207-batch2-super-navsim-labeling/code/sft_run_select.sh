#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/sft_environment.sh"
exec "$SUPER_PY" -B -u "$SUPER_TASK/code/sft_dispatch.py" select "$1" --stage "$2"
