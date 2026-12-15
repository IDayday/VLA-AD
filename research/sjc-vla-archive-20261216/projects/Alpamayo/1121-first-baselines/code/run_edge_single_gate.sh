#!/usr/bin/env bash
set -euo pipefail

code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$code/../../env.sh"
bash "$code/run_dlc_batch.sh" "$@"
exec "$UV_PROJECT_ENVIRONMENT/bin/python" -B "$code/edge_single.py" verify "$2" --require-dlc
