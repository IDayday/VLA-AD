#!/usr/bin/env bash
set -euo pipefail
task_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?Require queue allocation}"
[[ ${#devices[@]} -eq 16 ]]
python -B -u -m torch.distributed.run --standalone --nproc-per-node=16 "$task_dir/src/spatial_vlm_shift_policy.py" "$@"
python -B -u "$task_dir/src/spatial_vlm_shift_policy.py" "$@" --verify
