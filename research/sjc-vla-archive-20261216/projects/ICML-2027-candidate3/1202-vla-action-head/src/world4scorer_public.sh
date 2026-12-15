#!/usr/bin/env bash
set -euo pipefail
phase="${1:?Expected a World4Scorer stage}"
scope="${2:?Expected scope or metric version}"
task=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$task"
case "$phase" in
  infer)
    python3 -B src/world4scorer_public.py infer --scope "$scope" --world 16
    ;;
  replay)
    python3 -B src/world4scorer_public_control.py --scope "$scope" --workers "${3:?Expected workers}"
    if [[ "$scope" == gate ]]; then
        python3 -B src/world4scorer_public_queue.py full
    fi
    ;;
  native)
    for phase in seal score merge; do
      python3 -B src/native/score_many.py "$phase" --split TEST --version "$scope" +        --predictions "$task/cache/world4scorer-public/full/predictions/POLICIES.json" +        --output "$task/evidence/native/world4scorer-public/$scope" --workers "${3:?Expected workers}"
    done
    python3 -B src/world4scorer_public_report.py report --version "$scope"
    ;;
  *) exit 64 ;;
esac
