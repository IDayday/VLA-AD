#!/usr/bin/env bash
set -euo pipefail

task=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cache="$task/cache/credit_inertia"
dev="$cache/TUNE-dev"
native="$task/evidence/native/credit_inertia/TUNE-dev"
panel="$task/evidence/native/tune-panels/dev.json"
cd "$task"

case "${1:?Expected gpu, proposals or native}" in
  gpu)
    export PYTHONPATH="$task/cache/vlm-deps${PYTHONPATH:+:$PYTHONPATH}"
    python3 -B src/policy_credit_features.py --split TUNE-dev --out "$dev/current" --world 16
    python3 -B src/credit_inertia_history.py --scope TUNE-dev --output "$dev/previous" --world 16
    python3 -B src/credit_inertia_history.py --scope TRAIN-audit --output "$cache/train-history-audit" --world 16
    ;;
  proposals)
    python3 -B src/credit_inertia_history_audit.py --scope TRAIN-audit --input "$cache/train-history-audit"
    python3 -B src/credit_inertia_predict.py --workers "${2:?Expected CPU worker count}" \
      --mode online-memory --mode history-ctra --mode history-previous-vla \
      --menu "$dev/current" --previous-vla "$dev/previous" --output "$dev/predictions"
    ;;
  native)
    workers="${2:?Expected CPU worker count}"
    for version in v1.1 v2.2; do
      for phase in seal score merge; do
        python3 -B src/native/score_many.py "$phase" --version "$version" --split TUNE \
          --predictions "$dev/predictions/POLICIES.json" --panel "$panel" \
          --output "$native/$version" --workers "$workers"
      done
    done
    python3 -B src/credit_inertia_select.py select --predictions "$dev/predictions"
    ;;
  *) exit 64 ;;
esac
