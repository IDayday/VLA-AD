#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python_bin="${LORA_VLM_EVAL_PYTHON:-python}"
if [[ "${1:-}" == gate ]]; then
  shift
  exec "$python_bin" -u -B "$src/lora_vlm_eval_gate.py" "$@"
fi
exec "$python_bin" -u -B "$src/lora_vlm_eval.py" "$@"
