#!/usr/bin/env bash
set -euo pipefail
task_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
destination=${1:?Required cache root}
shift
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?Require queue device assignment}"
[[ ${#devices[@]} -eq 16 && $# -ge 1 ]]
export PYTHONPATH="$task_dir/cache/vlm-deps${PYTHONPATH:+:$PYTHONPATH}"
for panel in "$@"; do
    output="$destination/$panel"
    /mnt/workspace/compute-pool/bin/pool progress --phase "spatial_vlm_backfill_${panel}" --completed 0 --total 1
    python -B -u -m torch.distributed.run --standalone --nproc-per-node=16 "$task_dir/src/spatial_vlm_full_extract.py" \
        extract --panel "$panel" --out "$output"
    python -B -u "$task_dir/src/spatial_vlm_full_extract.py" verify --panel "$panel" --out "$output"
    /mnt/workspace/compute-pool/bin/pool progress --phase "spatial_vlm_backfill_${panel}" --completed 1 --total 1
done
