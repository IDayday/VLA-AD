#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${QDRIVE_PREFIX_PYTHON:-/mnt/workspace/Qwen-Drive/1125-qwen_drive_integration/work/env/bin/python}
workers=${QDRIVE_PREFIX_WORKERS_PER_DEVICE:-1}
chunk_size=${QDRIVE_PREFIX_CHUNK_SIZE:-64}
output=${1:?Usage: qdrive_prefix_extract_16.sh OUTPUT [TRAIN-20k TUNE-dev TUNE-confirmation TEST NAVHARD]}
shift
if [[ $# -eq 0 ]]; then set -- TRAIN-20k TUNE-dev; fi
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-}"
if [[ ${#devices[@]} -ne 16 || ! $workers =~ ^[1-9][0-9]*$ ]] ||
   [[ $(printf '%s\n' "${devices[@]}" | sort -u | wc -l) -ne 16 ]]; then
    echo 'Expected 16 distinct allocated devices and a positive number of workers per device' >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
world=$((16 * workers))
subset=()
if [[ -n "${QDRIVE_PREFIX_LIMIT:-}" ]]; then
    subset=(--limit "$QDRIVE_PREFIX_LIMIT")
fi
for part in "$@"; do
    panel=()
    case "$part" in
        TRAIN-4k|TRAIN-20k) split=TRAIN; panel=(--panel "$part") ;;
        TUNE-dev|TUNE-confirmation) split=TUNE; panel=(--panel "$part") ;;
        TEST|NAVHARD) split=$part; panel=(--panel "$part") ;;
        TRAIN|TUNE) split=$part ;;
        *) echo "Unknown Qwen extraction panel $part" >&2; exit 2 ;;
    esac
    dest="$output/$part"
    mkdir -p "$dest/logs"
    jobs=()
    for ((rank=0;rank<world;rank++)); do
        CUDA_VISIBLE_DEVICES=${devices[rank%16]} "$python_bin" -u -B "$src/qdrive_prefix_extract.py" extract \
            --split "$split" --rank "$rank" --world "$world" --output "$dest" --chunk-size "$chunk_size" \
            "${panel[@]}" "${subset[@]}" \
            >> "$dest/logs/rank-$rank.log" 2>&1 &
        jobs+=("$!")
    done
    broken=0
    for pid in "${jobs[@]}"; do
        if ! wait "$pid"; then broken=1; fi
    done
    if [[ $broken -ne 0 ]]; then exit 1; fi
    verify=()
    if [[ ${#subset[@]} -ne 0 ]]; then verify=(--allow-partial); fi
    "$python_bin" -B "$src/qdrive_prefix_extract.py" verify --split "$split" --output "$dest" "${panel[@]}" "${verify[@]}"
done
