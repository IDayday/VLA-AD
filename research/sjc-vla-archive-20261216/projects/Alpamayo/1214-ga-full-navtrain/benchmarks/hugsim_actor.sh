#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../code/environment.sh"
exec "$PY" "$@"
