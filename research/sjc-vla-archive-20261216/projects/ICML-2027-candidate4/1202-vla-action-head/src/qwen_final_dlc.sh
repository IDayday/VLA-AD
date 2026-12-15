#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$src/.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python=${QWEN_FINAL_PYTHON:-python3}
case "${1:?stage required}" in
    freeze) exec "$python" -u -B "$src/qwen_final_evaluation.py" freeze --family "${2:?scratch or grid}" ;;
    infer) exec "$python" -u -B "$src/qwen_final_evaluation.py" infer --split "${2:?TEST or NAVHARD}" --devices "${QWEN_FINAL_GPU_COUNT:-16}" --batch "${QWEN_FINAL_BATCH:-256}" ;;
    score) exec "$python" -u -B "$src/qwen_final_score.py" score --protocol "${2:?v1/v2/navhard}" --workers "${QWEN_FINAL_WORKERS:-32}" ;;
    report) exec "$python" -u -B "$src/qwen_final_report.py" ;;
    *) echo 'Supported stages are freeze, infer, score, and report' >&2; exit 2 ;;
esac
