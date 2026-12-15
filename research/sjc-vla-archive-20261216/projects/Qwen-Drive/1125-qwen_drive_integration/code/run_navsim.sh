#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
version=1
score_file=pdms.json
if [[ "${1:-}" == --v2 ]]; then
    version=2
    score_file=epdms.json
    shift
fi
if [[ $# -lt 3 ]]; then
    printf 'Usage: %s [--v2] <il|rl> <new-output-dir> --token TOKEN [--token TOKEN ...]\n' "$0" >&2
    printf '       %s --v2 <il|rl> <new-output-dir> --navhard-group GROUP [--navhard-group GROUP ...]\n' "$0" >&2
    exit 2
fi
head="$1"
output="$2"
shift 2
for arg in "$@"; do
    if [[ "$version" == 1 && ( "$arg" == --navhard-group || "$arg" == --navhard-group=* ) ]]; then
        printf 'NAVHARD requires --v2\n' >&2
        exit 2
    fi
done
mkdir -p "$(dirname -- "$output")"
mkdir -- "$output"
"$task/code/run_model.sh" "$task/code/navsim_infer.py" "$head" "$output/predictions.jsonl" "$@"
exec /usr/local/bin/python3.12 -B "$task/code/navsim_score.py" --version "$version" \
    "$output/predictions.jsonl" "$output/$score_file"
