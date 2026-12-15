#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=runtime/public_planner_teacher/value
printf '%s  %s\n' e202719b72d1f4f610bc8f3ca7b328bad649d723f168a441012b4af194d22bb7 "$root/panel512.json" | sha256sum --check --strict
case "${1:-}" in
  infer)
    exec "${VALUE_PYTHON:-python3}" -B src/public_planner_teacher_value.py launch \
      --device cuda --devices 16 --out "${2:-$root/formal-plans}"
    ;;
  score)
    exec "${VALUE_PYTHON:-python3}" -B src/public_planner_teacher_value_score.py \
      --workers-per-protocol "${VALUE_SCORE_WORKERS_PER_PROTOCOL:-8}" \
      --plans "${2:-$root/formal-plans}" --out "${3:-$root/formal-scores}"
    ;;
  *)
    printf '%s\n' 'Usage: public_planner_teacher_value_run.sh infer [output] | score [input] [output]' >&2
    exit 2
    ;;
esac
