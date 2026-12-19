#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ ! -f private/navtrain8_pdms_v1/READY.json ]]; then
    python3 -Bu ground_truth.py
    python3 -Bu replay_sample.py
    python3 -Bu compare.py
    cp summary.json pilot.json
    python3 -Bu score_all.py all "${WORKERS:-8}"
    python3 -Bu merge.py
    python3 -Bu build.py
fi
python3 -Bu validate.py
python3 -Bu paired.py
python3 -Bu verify.py
