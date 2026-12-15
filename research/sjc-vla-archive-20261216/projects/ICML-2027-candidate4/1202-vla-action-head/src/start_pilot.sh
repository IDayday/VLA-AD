#!/usr/bin/env bash
set -euo pipefail
python3 -u -B src/check_head_smoke.py
exec python3 -u -B src/train_grid.py --config config/pilot-grid.json --output runs/pilot-v1 --devices 16
