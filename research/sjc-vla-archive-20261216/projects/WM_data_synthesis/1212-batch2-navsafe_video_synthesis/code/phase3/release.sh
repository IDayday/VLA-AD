#!/usr/bin/env bash
# CPU checks only. No scheduling, rendering or training.
set -euo pipefail
cd "$(dirname "$0")/../.."
p=work/phase3
exec 9>"$p/.release.lock"
flock -n 9
test -s "$p/recovery/summary.json"
if [[ -s "$p/render-inputs/excluded.json" ]]; then
    bash code/run.sh phase3/retry_inputs
fi
if [[ ! -s "$p/render-inputs/inputs-ready.json" ]]; then
    bash code/run.sh phase3/editpack "$p/picked/edits.jsonl" "$p/render-inputs" --nodes 3 --workers 3
fi
if [[ ! -s "$p/formal/inputs-ready.json" ]]; then
    bash code/run.sh phase3/supplement
fi
if [[ ! -s "$p/conditioned/inputs-ready.json" ]]; then
    test -s records/phase3/dsw-retry.json
    bash code/phase3/offline.sh
    bash code/run.sh phase3/conditioned
fi
bash code/phase3/offline.sh
bash code/run.sh phase3/audit_release
bash code/run.sh phase3/draws
bash code/run.sh phase3/meeting "$p/conditioned/edits.jsonl" records/phase3/meetings.json
bash code/run.sh phase3/exemplars
bash code/run.sh phase3/visual "$p/conditioned/edits.jsonl"
bash code/run.sh phase3/handoff
bash code/run.sh phase3/prelaunch
echo ALL_OFFLINE_CHECKS_PASSED
