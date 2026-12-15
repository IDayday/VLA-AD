#!/usr/bin/env bash
set -euo pipefail
umask 077

task=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
phase="${1:?Expected phase}"
scope="${2:?Expected registered panel}"
cd "$task"

if [[ "$phase" == infer ]]; then
    export PYTHONPATH="$task/cache/vlm-deps${PYTHONPATH:+:$PYTHONPATH}"
    python3 -B src/credit_inertia_agentinput_export.py --scope "$scope" --world 16
elif [[ "$phase" == masks ]]; then
    python3 -B src/credit_inertia_agentinput_score.py --scope "$scope" --workers "${3:?Expected workers}"
elif [[ "$phase" == native ]]; then
    case "$scope" in
        TUNE-dev)
            split=TUNE
            panel=(--panel "$task/evidence/native/tune-panels/dev.json")
            versions=(v1.1 v2.2)
            ;;
        TUNE-confirmation)
            split=TUNE
            panel=(--panel "$task/evidence/native/tune-panels/confirmation.json")
            versions=(v1.1 v2.2)
            ;;
        TEST) split=TEST; panel=(); versions=(v1.1 v2.2) ;;
        NAVHARD) split=NAVHARD; panel=(); versions=(v2.2) ;;
        *) exit 64 ;;
    esac
    pred="$task/cache/agentinput-inertia-v1/$scope/predictions/POLICIES.json"
    rated="$task/evidence/native/agentinput-inertia-v1/$scope"
    for version in "${versions[@]}"; do
        for step in seal score merge; do
            python3 -B src/native/score_many.py "$step" --split "$split" --version "$version" \
                --predictions "$pred" --output "$rated/$version" --workers "${3:?Expected workers}" "${panel[@]}"
        done
    done
    python3 -B src/credit_inertia_agentinput_report.py report --scope "$scope"
else
    exit 64
fi
