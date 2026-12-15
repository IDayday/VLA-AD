#!/usr/bin/env bash
set -euo pipefail
export QDRIVE_PREFIX_LIMIT=64 QDRIVE_PREFIX_CHUNK_SIZE=4
bash src/qdrive_prefix_extract_16.sh "$PWD/runs/qdrive-gate" TRAIN-20k
python -B src/qdrive_gate_check.py
