#!/usr/bin/env bash
set -euo pipefail
pilot=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$pilot"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
detector=${1:?specify ssdlite or rcnn}
for profile in constant endpoints late; do
  for menu in qwen fixed; do
    for training in mixed constant; do
      python3 -Bu src/motion_metric_readout.py --profile "$profile" --menu "$menu" --training "$training" --detector "$detector" --wait
    done
  done
done
