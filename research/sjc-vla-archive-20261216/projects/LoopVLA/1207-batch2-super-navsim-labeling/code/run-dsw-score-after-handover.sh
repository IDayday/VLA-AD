#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"
run="$SUPER_TASK/work/navtest-s20261121"
handover="$run/dlc-handover"
exec 9>"$run/runner.lock"
flock -w 30 9
rm -f "$run/inference-exit.json"
script="$SUPER_TASK/code/full_navtest.py"
"$SUPER_PY" -u "$script" score --version 1 --workers 2 >> "$run/score-v1.log" 2>&1 &
v1=$!
"$SUPER_PY" -u "$script" score --version 2 --workers 4 >> "$run/score-v2.log" 2>&1 &
v2=$!
printf '{"supervisor":%s,"v1":%s,"v2":%s}\n' "$$" "$v1" "$v2" > "$handover/scorer-pids.json"
status=0
wait "$v1" || status=2
wait "$v2" || status=2
if [[ "$status" != 0 ]]; then exit "$status"; fi
for i in {1..60}; do
    count=0
    for j in 01 02 03; do
        if [[ -e "$handover/shard-$j/finished.json" && -e "$SUPER_TASK/../../compute-pool/pools/main/results/loopvla-b2-super-navtest-s20261121-$j.json" ]]; then
            count=$((count+1))
        fi
    done
    if [[ "$count" == 3 ]]; then break; fi
    sleep 5
done
"$SUPER_PY" -B -u "$SUPER_TASK/code/dlc_navtest.py" accept
"$SUPER_PY" -B -u "$script" finish
"$SUPER_PY" -B -u "$SUPER_TASK/code/navtest_coc_quality.py" --render-review
"$SUPER_PY" -B -u "$SUPER_TASK/code/report.py"
