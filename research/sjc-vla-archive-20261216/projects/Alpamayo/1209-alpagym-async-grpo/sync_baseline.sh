#!/usr/bin/env bash
set -euo pipefail
rank=${1:?Node rank required}
pod=${2:?Expected pod required}
master=${3:?Rendezvous address required}
attempt=${4:?Run name required}
scope=${5:-expert}
groups=${6:-96}
passes=${7:-3}
batch_size=${8:-0}
[[ $(hostname) == "$pod" && $attempt =~ ^[a-z0-9_-]+$ ]]
package=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
scenarios=${9:-"$package/scenes-192.json"}
dispatch=${10:-fixed}
warmup_passes=${11:-1}
seed=${12:-20261208}
replicas=${13:-1}
pipeline=${14:-stock}
replay_width=${15:-4}
[[ $dispatch == fixed || $dispatch == shared ]]
root=$(mktemp -d "/tmp/alpagym-async-sync-${rank}.XXXXXXXX")
evidence="$package/evidence/$attempt-r$rank"
cluster="$package/work/$attempt"
mkdir "$evidence"
metrics_pid=
finish() {
    code=$?
    if [[ -n $metrics_pid ]]; then
        touch "$root/stop-accelerators"
        wait "$metrics_pid" || true
        [[ ! -f "$root/accelerators.jsonl" ]] || cp -- "$root/accelerators.jsonl" "$evidence/"
    fi
    if [[ -f "$root/evidence/result.json" ]]; then
        cp -- "$root/evidence/result.json" "$evidence/"
    fi
    if [[ -f "$root/launch.log" ]]; then
        cp -- "$root/launch.log" "$evidence/"
    fi
    for trace in "$root"/job/batch-driver-*/inference.jsonl; do
        if [[ -f "$trace" ]]; then
            cat -- "$trace" >> "$evidence/rollout-inference.jsonl"
        fi
    done
    if [[ $pipeline != stock ]]; then
        for trace in "$root"/job/lane-*/replay/inference.jsonl; do
            [[ ! -f "$trace" ]] || cat -- "$trace" >> "$evidence/native-inference.jsonl"
        done
    fi
    if [[ $dispatch == shared ]]; then
        for trace in "$root"/job/lane-*/prefetch.jsonl; do
            [[ ! -f "$trace" ]] || cat -- "$trace" >> "$evidence/rollout-prefetch.jsonl"
        done
        for trace in "$root"/job/lane-*/renderer-prefetch.jsonl; do
            [[ ! -f "$trace" ]] || cat -- "$trace" >> "$evidence/renderer-prefetch.jsonl"
        done
    fi
    if (( code != 0 )); then
        find "$root/evidence" -maxdepth 1 -type f -name '*.log' -exec cp -- {} "$evidence/" \;
    fi
    python3 -B -c 'import shutil,sys; shutil.rmtree(sys.argv[1])' "$root"
    exit "$code"
}
trap finish EXIT
mkdir "$root/evidence"
export ALPASIM_WORK_DIR="$root" NCCL_SOCKET_IFNAME=net0 NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN
export PYTHONDONTWRITEBYTECODE=1
python3 -B "$package/collect_accelerators.py" "$pod" "$root/accelerators.jsonl" "$root/stop-accelerators" &
metrics_pid=$!
sha256sum -c "$package/evidence/sync-release.sha256" > "$root/launch.log"
entry=/mnt/data/alpasim/0.197.0-ppu22/alpagym/multinode/run
sampling=()
case "$pipeline" in
    stock) ;;
    pipeline|prefix)
        [[ $batch_size == 0 && $dispatch == fixed ]]
        entry="$package/src/run-sync"
        [[ $replay_width == 1 || $replay_width == 2 || $replay_width == 4 || $replay_width == 8 ]]
        export ALPAGYM_OVERLAP_REPLAY_WRITE=1 ALPAGYM_SYNC_EXPERT_BATCH_WIDTH="$replay_width" ALPAGYM_PREFIX_CACHE_ENTRIES=0
        if [[ $pipeline == prefix ]]; then
            export ALPAGYM_PREFIX_CACHE_ENTRIES=2
        fi
        ;;
    *) exit 2 ;;
esac
if [[ "$batch_size" != 0 ]]; then
    entry="$package/src/run-sync"
    sampling+=(--rollout-batch-size "$batch_size" --rollout-driver-replicas "$replicas")
fi
if [[ $dispatch == shared ]]; then
    entry="$package/src/run-sync"
    sampling+=(--shared-rollout-queue --rollout-prefetch --rollout-warmup-passes "$warmup_passes")
fi
"$entry" "${sampling[@]}" \
    --model edge --scope "$scope" --nodes 3 --node-rank "$rank" \
    --master-addr "$master" --master-port 23619 --cluster-dir "$cluster" \
    --scenario-file "$scenarios" --group-size 2 --groups "$groups" \
    --steps 25 --passes "$passes" --seed "$seed" --port 24600 \
    --output "$root/job" --evidence "$root/evidence" >> "$root/launch.log" 2>&1
