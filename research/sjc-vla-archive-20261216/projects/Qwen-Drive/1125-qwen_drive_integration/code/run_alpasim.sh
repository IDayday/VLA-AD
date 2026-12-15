#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
exec "$shared/public/envs/alpasim-common/bin/python" -B "$task/code/alpasim_run.py" "$@"
