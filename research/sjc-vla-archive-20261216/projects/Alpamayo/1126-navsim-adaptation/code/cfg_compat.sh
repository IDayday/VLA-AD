#!/bin/bash
# Apply a one-file SDK compatibility patch only to this private process namespace.
set -eu
code=$(cd "$(dirname "$0")" && pwd)
src="$code/../../public/tools/alpamayo1-5/src/alpamayo1_5/models/alpamayo1_5.py"
replacement="$code/../work/navigation/alpamayo1_5.py"
exec unshare --user --map-root-user --mount --propagation private bash -c '
    set -eu
    mount --bind "$1" "$2"
    mount -o remount,bind,ro "$2"
    shift 2
    exec "$@"
' bash "$replacement" "$src" "$@"
