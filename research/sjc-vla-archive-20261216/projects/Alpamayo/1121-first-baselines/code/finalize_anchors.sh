#!/usr/bin/env bash
set -euo pipefail

task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$task/../env.sh"
python="$UV_PROJECT_ENVIRONMENT/bin/python"
work="$task/work"

"$python" -B "$task/code/anchor_summary.py" final
"$python" -B "$task/code/render_report.py" "$work/aggregation/final-913/campaign-metrics.json" \
    --acceptance "$work/acceptance/dlc-edge-v1/acceptance.json" \
    --acceptance "$work/acceptance/dlc-alpa15-v3/acceptance.json" \
    --acceptance "$work/acceptance/dlc-recog-il-v1/acceptance.json" \
    --acceptance "$work/acceptance/dlc-recog-rl-v1/acceptance.json" \
    --anchor-summary "$work/representations/summary.json"
