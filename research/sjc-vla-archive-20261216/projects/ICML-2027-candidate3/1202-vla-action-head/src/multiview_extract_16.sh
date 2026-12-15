#!/usr/bin/env bash
set -euo pipefail
src_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
task_dir=$(dirname -- "$src_dir")
python_bin=${MULTIVIEW_PYTHON:-python}
processes=${MULTIVIEW_PROCESSES_PER_DEVICE:-2}
chunk_size=${MULTIVIEW_CHUNK_SIZE:-64}
output=${1:?Usage: multiview_extract_16.sh OUTPUT [TRAIN TUNE TEST NAVHARD]}
shift
if [[ $# -eq 0 ]]; then set -- TRAIN TUNE TEST NAVHARD; fi
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-}"
if [[ ${#devices[@]} -ne 16 || ! $processes =~ ^[1-9][0-9]*$ ]]; then
    echo 'Expected 16 allocated devices and a positive process count per device' >&2
    exit 2
fi
if [[ $(printf '%s\n' "${devices[@]}" | sort -u | wc -l) -ne 16 ]]; then
    echo 'Expected 16 distinct device IDs' >&2
    exit 2
fi
export PYTHONPATH="$task_dir/cache/vlm-deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
world=$((16 * processes))
for split in "$@"; do
    destination="$output/$split"
    mkdir -p -- "$destination/logs"
    pids=()
    for ((rank=0; rank<world; rank++)); do
        device=${devices[rank%16]}
        CUDA_VISIBLE_DEVICES="$device" "$python_bin" -u -B "$src_dir/multiview_extract.py" extract \
            --output "$destination" --split "$split" --rank "$rank" --world "$world" \
            --chunk-size "$chunk_size" >>"$destination/logs/rank-$rank.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for rank in "${!pids[@]}"; do
        if ! wait "${pids[rank]}"; then
            echo "$split rank $rank failed. See $destination/logs/rank-$rank.log" >&2
            failed=1
        fi
    done
    if [[ $failed -eq 1 ]]; then exit 1; fi
    "$python_bin" -u -B "$src_dir/multiview_extract.py" verify --split "$split" --output "$destination"
done
