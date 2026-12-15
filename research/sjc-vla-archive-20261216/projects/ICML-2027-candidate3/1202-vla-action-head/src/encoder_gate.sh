#!/usr/bin/env bash
set -euo pipefail
task_dir=$(pwd)
manifest="$task_dir/configs/encoder-gate.json"
destination="$task_dir/runs/encoder-gate"
mkdir -p "$destination"
export PYTHONPATH="$task_dir/cache/vlm-deps${PYTHONPATH:+:$PYTHONPATH}"
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?}"
[[ ${#devices[@]} -eq 16 ]]
dates=$(date -u +%FT%TZ)
echo "Starting real 32-worker gate on $(hostname) at $dates"
pids=()
for ((rank=0; rank<32; rank++)); do
    CUDA_VISIBLE_DEVICES="${devices[rank%16]}" python -B -u src/vlm_extract.py extract \
        --manifest "$manifest" --output "$destination" --split TRAIN --rank "$rank" --world 32 \
        --chunk-size 4 >"$destination/rank-$rank.log" 2>&1 &
    pids+=("$!")
done
exit_code=0
for rank in "${!pids[@]}"; do
    wait "${pids[rank]}" || exit_code=1
done
if [[ $exit_code -ne 0 ]]; then exit "$exit_code"; fi
python -B src/vlm_extract.py verify --manifest "$manifest" --output "$destination"
python -B src/verify_gate.py
