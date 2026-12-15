#!/usr/bin/env bash
set -euo pipefail

task=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
panel="${1:?Expected panel name}"
workers="${2:?Expected CPU worker count}"
predictions="${3:?Expected complete prediction run directory}"
python_bin="${CHAINFLOW_PYTHON:-python3}"
case "$panel" in
  train|dsw|gate) split=TRAIN ;;
  dev|confirmation) split=TUNE ;;
  *) exit 64 ;;
esac

if [[ "$("$python_bin" -B -c 'import json, sys; r=json.load(open(sys.argv[1])); print(r["status"], r["panel"], r["split"])' "$predictions/ACCEPTANCE.json")" != "PASS $panel $split" ]]; then
  echo "Prediction receipt does not match the requested panel" >&2
  exit 78
fi
cd "$task"
for version in v1.1 v2.2; do
  for phase in seal score merge; do
    "$python_bin" -B src/native/score_many.py "$phase" \
      --split "$split" --version "$version" --workers "$workers" \
      --predictions "$predictions/POLICIES.json" --panel "$predictions/PANEL.json" \
      --output "$task/evidence/native/chainflow-85k/$panel/$version"
  done
done
