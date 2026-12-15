#!/usr/bin/env bash
set -euo pipefail
rank=${1:?Rank required}
pod=${2:?Pod required}
master=${3:?Rendezvous address required}
attempt=${4:?Run name required}
members=${5:?Ordered Pods required}
shift 5
IFS=, read -r -a member_list <<< "$members"
local_options=()
if (( ${#member_list[@]} == 1 )); then
    local_options+=(--local-smoke)
fi
[[ $(hostname) == "$pod" && $attempt =~ ^[a-z0-9_-]+$ ]]
package=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(mktemp -d "/tmp/alpagym-async-run-${rank}.XXXXXXXX")
evidence="$package/evidence/$attempt-r$rank"
mkdir "$evidence"
metrics_pid=
finish() {
    code=$?
    if [[ -n $metrics_pid ]]; then
        touch "$root/stop-accelerators"
        wait "$metrics_pid" || true
        [[ ! -f "$root/accelerators.jsonl" ]] || cp -- "$root/accelerators.jsonl" "$evidence/"
    fi
    if [[ -f "$root/launch.log" ]]; then
        cp -- "$root/launch.log" "$evidence/"
    fi
    if [[ -f "$root/evidence/result.json" ]]; then
        cp -- "$root/evidence/result.json" "$evidence/"
        python3 -B - "$root" "$evidence" <<'PYTHON' || code=1
import json
from pathlib import Path
import sys

root, evidence = map(Path, sys.argv[1:])
result = json.loads((root / "evidence/result.json").read_text())
if result.get("discard_consumed_replay"):
    archives = sum(1 for _ in root.glob("job/lane-*/replay/*/*.pt"))
    (evidence / "replay-retirement.json").write_text(json.dumps({"archives_remaining": archives}) + "\n")
    if archives:
        raise SystemExit("Consumed replay files remain after training")
PYTHON
    fi
    for trace in "$root"/job/trainer/timing-*.jsonl; do
        [[ ! -f "$trace" ]] || cp -- "$trace" "$evidence/"
    done
    for trace in "$root"/job/batch-driver-*/replay-writer.jsonl; do
        [[ ! -f "$trace" ]] || cat -- "$trace" >> "$evidence/batch-replay-writer.jsonl"
    done
    for trace in "$root"/job/batch-driver-*/inference.jsonl; do
        [[ ! -f "$trace" ]] || cat -- "$trace" >> "$evidence/rollout-inference.jsonl"
    done
    for trace in "$root"/job/lane-*/prefetch.jsonl; do
        [[ ! -f "$trace" ]] || cat -- "$trace" >> "$evidence/rollout-prefetch.jsonl"
    done
    for trace in "$root"/job/lane-*/renderer-prefetch.jsonl; do
        [[ ! -f "$trace" ]] || cat -- "$trace" >> "$evidence/renderer-prefetch.jsonl"
    done
    if [[ ${ALPAGYM_OVERLAP_REPLAY_WRITE:-0} == 1 ]]; then
        for trace in "$root"/job/lane-*/replay/inference.jsonl; do
            [[ ! -f "$trace" ]] || cat -- "$trace" >> "$evidence/native-inference.jsonl"
        done
    fi
    if (( code != 0 )); then
        find "$root/evidence" -maxdepth 1 -type f -name '*.log' -exec cp -- {} "$evidence/" \;
        find "$root/job" -maxdepth 2 -type f \( -name driver.log -o -name renderer.log -o -name physics.log \) \
            -printf '%P\n' | head -16 > "$evidence/service-logs.txt" || true
        while IFS= read -r rel; do
            tail -35 "$root/job/$rel" > "$evidence/${rel//\//-}"
        done < "$evidence/service-logs.txt"
    fi
    python3 -B -c 'import shutil,sys; shutil.rmtree(sys.argv[1])' "$root"
    exit "$code"
}
trap finish EXIT
mkdir "$root/evidence"
export ALPASIM_WORK_DIR="$root" NCCL_SOCKET_IFNAME=net0 NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN
python3 -B "$package/collect_accelerators.py" "$pod" "$root/accelerators.jsonl" "$root/stop-accelerators" &
metrics_pid=$!
bash "$package/src/run" --nodes "${#member_list[@]}" --node-rank "$rank" --members "$members" "${local_options[@]}" \
    --master-addr "$master" --master-port 23621 --cluster-dir "$package/work/$attempt" \
    --output "$root/job" --evidence "$root/evidence" "$@" > "$root/launch.log" 2>&1
