#!/usr/bin/env bash
set -eo pipefail

task_root=$(cd "$(dirname "$0")/.." && pwd)
cd "$task_root"
export wm_cpu_root=${1:-work/cpu-campaign}
mkdir -p "$wm_cpu_root/logs" "$wm_cpu_root/native"

python -B - <<'PY' > "$wm_cpu_root/category-order.txt"
import json
with open('inputs/navsafe-ranking.json') as source:
    for row in json.load(source)['ranking']:
        if row['planned_samples']:
            print(row['category'])
PY

run_category() {
    local event_code=$1
    local run_root=$wm_cpu_root
    bash code/run.sh scan_windows --category "$event_code" --quota 720 --attempts 242443 \
         --workers 1 --out "$run_root/geometry/$event_code" &&
    bash code/run.sh native_eval "$run_root/geometry/$event_code/$event_code.json" \
         "$run_root/native/$event_code.json"
}
export -f run_category
xargs -P 5 -I '{}' bash -c 'run_category "$1" > "$wm_cpu_root/logs/$1.log" 2>&1' _ '{}' \
    < "$wm_cpu_root/category-order.txt"

bash code/run.sh allocate_cases "$wm_cpu_root/native" inputs/qualified-scenes.json
if [[ $(python -B -c 'import json; print(json.load(open("inputs/qualified-scenes.summary.json"))["selected"])') -gt 0 ]]; then
    bash code/run.sh prepare_inputs inputs/qualified-scenes.json inputs/qualified-camera-edits.jsonl --workers 4 --direct-frames
    bash code/run.sh make_render_plan inputs/qualified-camera-edits.jsonl work/queue-previews/qualified
fi
