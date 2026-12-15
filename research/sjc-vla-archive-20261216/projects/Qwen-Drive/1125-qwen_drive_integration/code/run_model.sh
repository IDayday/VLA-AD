#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
# Add the simulator's service packages after the task Python environment and
# its PPU Torch. A .pth file installed by prepare_env.sh sets that precedence.
exec "$task/work/env/bin/python" -B "$@"
