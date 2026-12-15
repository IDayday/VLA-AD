#!/usr/bin/env bash
# Extend existing labels on CPU, leaving the 4k immutable source rows intact.
set -euo pipefail

workers=${1:-48}
python=${POOL_TASK_PYTHON:-/usr/local/bin/python3.12}
for version in v2.2 v1.1; do
    "$python" -B src/clean_bank_score.py \
        --panel cache/clean_bank/TRAIN-add16k.json \
        --output "cache/clean_bank/$version-TRAIN-add16k" \
        --version "$version" --workers "$workers" --block 24 --verify 1
    "$python" -B src/clean_bank_expand.py combine --version "$version"
done
