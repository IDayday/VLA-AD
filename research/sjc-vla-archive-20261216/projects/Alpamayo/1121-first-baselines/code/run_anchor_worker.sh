#!/usr/bin/env bash
set -euo pipefail
task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$task/../env.sh"
case "$1" in
    1.5) sdk=alpamayo1-5 ;;
    edge) sdk=alpamayo2-edge ;;
    *) exit 2 ;;
esac
model=$1
shift
export PYTHONPATH="$ALPAMAYO_ROOT/public/tools/$sdk/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
command=("$ALPAMAYO_ROOT/public/envs/alpamayo-drivers-ppu22/bin/python" -B "$task/code/anchor_replay.py" "$@")
if [[ "$model" == 1.5 ]]; then
    exec "$ALPAMAYO_ROOT/bin/with-team-weights-readonly" "${command[@]}"
fi
exec "${command[@]}"
