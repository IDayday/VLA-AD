#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/environment.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ $1 == hugsim ]]; then
    lib="$PROJECT/1121-first-baselines/work/hugsim/runtime/syslibs/usr/lib/x86_64-linux-gnu"
    export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
cd "$STAGE4"
exec /usr/local/bin/python3 -B "$HERE/early_bench.py" "$@"
