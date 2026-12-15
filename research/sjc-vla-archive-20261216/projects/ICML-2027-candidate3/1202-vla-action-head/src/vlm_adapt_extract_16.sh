#!/usr/bin/env bash
set -euo pipefail
task_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
destination=${1:?Required output directory}
shift
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?Require queue device assignment}"
[[ ${#devices[@]} -eq 16 && $# -ge 1 ]]
export PYTHONPATH="$task_dir/cache/vlm-deps${PYTHONPATH:+:$PYTHONPATH}"
for panel in "$@"; do
    output="$destination/$panel"
    mkdir -p "$output/logs"
    pids=()
    for ((rank=0; rank<16; rank++)); do
        CUDA_VISIBLE_DEVICES="${devices[rank]}" python -B -u "$task_dir/src/vlm_adapt_extract.py" \
            --panel "$panel" --rank "$rank" --output "$output" > "$output/logs/rank-$rank.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    if ! python -B -u "$task_dir/src/vlm_adapt_monitor.py" "$panel" "$output" "${pids[@]}"; then
        echo "Could not verify $panel; waiting for rank exit receipts" >&2
        failed=1
    fi
    for rank in "${!pids[@]}"; do
        if ! wait "${pids[rank]}"; then
            echo "$panel rank $rank failed. Inspect $output/logs/rank-$rank.log" >&2
            failed=1
        fi
    done
    [[ $failed -eq 0 ]]
done
