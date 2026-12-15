#!/usr/bin/env bash
set -euo pipefail
python3 -B src/check_raw_smoke.py
exec python3 -u -B src/raw_vlm_pack.py launch --root runtime/raw_vlm_causal_v1 --split TRAIN TUNE TEST NAVHARD --gpus 16 --processes-per-device 2
