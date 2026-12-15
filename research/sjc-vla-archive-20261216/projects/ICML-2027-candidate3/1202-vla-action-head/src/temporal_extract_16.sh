#!/usr/bin/env bash
set -euo pipefail
task_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$task_dir/cache/vlm-deps${PYTHONPATH:+:$PYTHONPATH}"
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?}"
[[ ${#devices[@]} -eq 16 ]]
for part in "$@"; do
    out="$task_dir/cache/temporal-images-v1/$part"
    mkdir -p "$out"
    jobs=()
    for ((rank=0;rank<16;rank++)); do
        CUDA_VISIBLE_DEVICES="${devices[rank]}" python -B -u "$task_dir/src/temporal_images.py" extract --world 16 --rank "$rank" --panel "$part" --out "$out" >> "$out/worker-$rank.log" 2>&1 &
        jobs+=("$!")
    done
    failed=0
    for item in "${jobs[@]}"; do wait "$item" || failed=1; done
    [[ $failed -eq 0 ]]
    python -B "$task_dir/src/temporal_images.py" join --world 16 --panel "$part" --out "$out"
done
