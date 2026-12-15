#!/usr/bin/env bash
set -euo pipefail

code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
task=$(cd -- "$code/../.." && pwd)
source "$task/../env.sh"
work="$task/work/navsim"
mkdir -p "$work/cache/finalize"
export TMPDIR="$work/cache/finalize" XDG_CACHE_HOME="$work/cache/finalize"
export MPLCONFIGDIR="$work/cache/finalize/mpl" NUMBA_CACHE_DIR="$work/cache/finalize/numba"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
pool="$task/../../compute-pool/bin/pool"

done_count=0
for version in 1 2; do
    for model in 1.5 edge-single; do
        /usr/local/bin/python3 -B "$code/aggregate.py" --version "$version" --model "$model"
        done_count=$((done_count + 1))
        "$pool" progress --completed "$done_count" --total 4 --phase navsim_aggregation
    done
done
/usr/local/bin/python3 -B "$code/aggregate.py"

"$UV_PROJECT_ENVIRONMENT/bin/python" -B "$task/code/render_report.py" \
    "$task/work/aggregation/final-913/campaign-metrics.json" \
    --acceptance "$task/work/acceptance/dlc-edge-v1/acceptance.json" \
    --acceptance "$task/work/acceptance/dlc-alpa15-v3/acceptance.json" \
    --acceptance "$task/work/acceptance/dlc-recog-il-v1/acceptance.json" \
    --acceptance "$task/work/acceptance/dlc-recog-rl-v1/acceptance.json" \
    --anchor-summary "$task/work/representations/summary.json" \
    --edge-single-summary "$task/work/edge-single/summary-v1/summary.json" \
    --hugsim-summary "$task/work/hugsim/summary.json" \
    --navsim-summary "$work/summary/summary.json"
