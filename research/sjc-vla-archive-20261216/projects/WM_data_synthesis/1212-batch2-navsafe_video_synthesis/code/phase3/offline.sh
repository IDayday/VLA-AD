#!/bin/bash
# No cluster or accelerator dispatch. Reuse completed CPU receipts only.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=work/phase3
wait_ready() {
  while [[ ! -s "$1" ]]; do
    if [[ -s "$2" && "$(cat "$2")" != "0" ]]; then echo "Review $2"; exit 2; fi
    sleep 20
  done
}
wait_ready "$root/experts/summary.json" "$root/experts.exit"
wait_ready "$root/provisional/exclude.json" "$root/conditions.exit"
wait_ready "$root/clearance.exit" "$root/clearance.exit"
test "$(cat "$root/clearance.exit")" = 0
if [[ ! -s "$root/picked/selection.json" ]]; then
  bash code/run.sh phase3/select3 --out picked --exclude "$root/provisional/exclude.json"
fi
if [[ ! -s "$root/render-inputs/inputs-ready.json" ]]; then
  bash code/run.sh phase3/editpack "$root/picked/edits.jsonl" "$root/render-inputs" --nodes 3 --workers 3
fi
wait_ready "$root/drivers/summary.json" "$root/drivers.exit"
wait_ready "records/phase3/real-camera-checks.json" "$root/cameras.exit"
if [[ ! -s "$root/release/preparation.json" ]]; then
  bash code/run.sh phase3/mixture "$root/picked/edits.jsonl" "$root/release"
fi
bash code/run.sh phase3/validate_release
echo OFFLINE_COMPLETE
