#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
task=$(cd -- "$here/../.." && pwd)
source "$task/../env.sh"
single_summary=${1:-"$task/work/edge-single/summary-v1/summary.json"}

/usr/local/bin/python3 -B "$here/aggregate.py"
"$UV_PROJECT_ENVIRONMENT/bin/python" -B "$task/code/render_report.py" \
    "$task/work/aggregation/final-913/campaign-metrics.json" \
    --acceptance "$task/work/acceptance/dlc-edge-v1/acceptance.json" \
    --acceptance "$task/work/acceptance/dlc-alpa15-v3/acceptance.json" \
    --acceptance "$task/work/acceptance/dlc-recog-il-v1/acceptance.json" \
    --acceptance "$task/work/acceptance/dlc-recog-rl-v1/acceptance.json" \
    --anchor-summary "$task/work/representations/summary.json" \
    --edge-single-summary "$single_summary" \
    --hugsim-summary "$task/work/hugsim/summary.json"
