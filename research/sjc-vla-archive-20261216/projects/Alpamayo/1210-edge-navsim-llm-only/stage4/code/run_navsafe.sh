#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/environment.sh"
export SFT_EDGE_PY="$PY"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PROJECT/../compute-pool:$PYTHONPATH"
cd "$STAGE4"
exec /usr/local/bin/python3 -B "$HERE/navsafe_job.py" "$@"
