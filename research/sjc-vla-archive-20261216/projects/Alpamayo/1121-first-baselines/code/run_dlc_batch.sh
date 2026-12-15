#!/usr/bin/env bash
set -euo pipefail

task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$task/../env.sh"
python="$UV_PROJECT_ENVIRONMENT/bin/python"
command=("$python" -B "$task/code/run_batch.py" "$@")
model=$("$python" -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["model"])' "$1")
if [[ "$model" == 1.5 ]]; then
    exec "$task/../bin/with-team-weights-readonly" "${command[@]}"
fi
exec "${command[@]}"
