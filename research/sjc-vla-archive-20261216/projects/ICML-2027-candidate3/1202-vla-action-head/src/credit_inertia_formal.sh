#!/usr/bin/env bash
set -euo pipefail
umask 077

task=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
phase="${1:?Expected phase}"
scope="${2:?Expected registered formal panel}"
out="$task/cache/credit_inertia/formal/$scope"
scored="$task/evidence/native/credit_inertia-formal/$scope"
cd "$task"

case "$scope" in
  TUNE-confirmation)
    split=TUNE
    extra=(--panel "$task/evidence/native/tune-panels/confirmation.json")
    versions=(v1.1 v2.2)
    ;;
  TEST) split=TEST; extra=(); versions=(v1.1 v2.2) ;;
  NAVHARD) split=NAVHARD; extra=(); versions=(v2.2) ;;
  *) exit 64 ;;
esac

case "$phase" in
  history)
    export PYTHONPATH="$task/cache/vlm-deps${PYTHONPATH:+:$PYTHONPATH}"
    python3 -B src/credit_inertia_formal_history.py --scope "$scope" --output "$out/previous" --world 16
    ;;
  proposals)
    python3 -B src/credit_inertia_formal_predict.py --scope "$scope" --output "$out/predictions" --workers "${3:?Expected workers}"
    ;;
  native)
    workers="${3:?Expected workers}"
    for version in "${versions[@]}"; do
      for step in seal score merge; do
        python3 -B src/native/score_many.py "$step" --split "$split" --version "$version" \
          --predictions "$out/predictions/POLICIES.json" --output "$scored/$version" --workers "$workers" "${extra[@]}"
      done
    done
    python3 -B src/credit_inertia_formal_report.py --scope "$scope"
    ;;
  *) exit 64 ;;
esac
