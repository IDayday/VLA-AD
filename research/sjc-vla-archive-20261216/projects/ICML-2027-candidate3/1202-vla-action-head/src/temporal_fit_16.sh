#!/usr/bin/env bash
set -euo pipefail
python -B src/temporal_parity.py
python -B -u -m torch.distributed.run --standalone --nproc-per-node=16 src/temporal_train.py "$@"
