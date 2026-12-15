#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
node="${COMPUTE_POOL_NODE:-}"
case "$node" in
    dlczj2mff063pi2o-master-0|dlc15cu3grkqd5xb-master-0) ;;
    *) printf 'Node outside the Qwen-Drive baseline allocation: %s\n' "$node" >&2; exit 2 ;;
esac
cd "$root"
exec /usr/local/bin/python3.12 -B "$root/code/dispatch.py" "$@"
