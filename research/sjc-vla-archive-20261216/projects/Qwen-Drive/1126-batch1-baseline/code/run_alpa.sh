#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$root/../1125-qwen_drive_integration/code/runtime.sh"
exec "$shared/public/envs/alpasim-common/bin/python" -B "$root/code/batch_alpa.py" "$@"
