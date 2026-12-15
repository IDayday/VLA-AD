#!/usr/bin/env bash
# Score the first fixed clean-bank cohort on CPU with v2.2 completed first.
set -euo pipefail

workers=${1:-24}
python=${POOL_TASK_PYTHON:-/usr/local/bin/python3.12}
for version in v2.2 v1.1; do
    for panel in TRAIN-4k TUNE-dev; do
        "$python" -B src/clean_bank_score.py \
            --panel "cache/clean_bank/$panel.json" \
            --output "cache/clean_bank/$version-$panel" \
            --version "$version" --workers "$workers" --block 24 --verify 1
    done
done
