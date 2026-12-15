#!/usr/bin/env bash
set -euo pipefail
task_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
input=${1:?Required crossed-choice artifacts}
geometry=${2:?Required native trace artifacts}
scored=${3:?Required no-EC score output}
evidence=${4:?Required transfer summary output}
python -B -u "$task_dir/src/spatial_vlm_shift_native.py" score --input "$input" --out "$scored" --workers 48
python -B -u "$task_dir/src/spatial_vlm_shift_results.py" --scores "$scored" --geometry "$geometry" --out "$evidence"
