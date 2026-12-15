#!/usr/bin/env bash
set -euo pipefail
task=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
team=/mnt/data/alpasim/0.197.0-ppu22/public/envs/alpasim-common
export LD_LIBRARY_PATH="$team/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$task/vendor/NavSafe-infty:$task/vendor/navsafe-dependencies:$task/vendor/dependencies"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$team/bin/python" -B "$task/code/navsafe_score.py" "$@"
