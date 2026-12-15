#!/usr/bin/env bash
set -euo pipefail
task_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
split=${1:?Required observation split}
out=${2:?Required prediction output directory}
specs=${3:?Required frozen policy specification}
cache=${4:?Required observation cache root}
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?Require queue device assignment}"
[[ ${#devices[@]} -eq 16 ]]
arguments=(--split "$split" --out "$out" --specs "$specs" --cache "$cache")
python -B -u -m torch.distributed.run --standalone --nproc-per-node=16 "$task_dir/src/spatial_vlm_formal.py" predict "${arguments[@]}"
python -B -u "$task_dir/src/spatial_vlm_formal.py" merge "${arguments[@]}"
