#!/usr/bin/env bash
set -euo pipefail
task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$task/../env.sh"
exec "$UV_PROJECT_ENVIRONMENT/bin/python" -B "$task/code/anchor_batch.py" "$@"
