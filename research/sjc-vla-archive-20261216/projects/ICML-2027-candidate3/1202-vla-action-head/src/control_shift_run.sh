#!/usr/bin/env bash
# Re-evaluate frozen TUNE commands under each isolated actuator model on CPU.
set -euo pipefail

workers=${1:-28}
python=${POOL_TASK_PYTHON:-/usr/local/bin/python3.12}
for model in slow-steering slow-longitudinal; do
    "$python" -B src/control_shift.py labels --shift "$model" --panel TUNE-dev \
        --workers "$workers" --block 16 --verify 1
done
