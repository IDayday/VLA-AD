#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CUDA_VISIBLE_DEVICES=0
bash "$here/capture.sh" launch features smoke
bash "$here/capture.sh" launch teacher smoke
OPENBLAS_NUM_THREADS=1 python3 -Bu "$here/fit.py" pack smoke
OPENBLAS_NUM_THREADS=1 python3 -Bu "$here/fit.py" grid smoke
