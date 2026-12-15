#!/usr/bin/env bash
set -euo pipefail
python -B -u src/paired_motion_train.py --out runs/paired-motion-16gate-v1 --smoke --epochs 2 --batch 2
python -B -u src/paired_motion_gate.py --dsw runs/paired-motion-dsw --target runs/paired-motion-16gate-v1
