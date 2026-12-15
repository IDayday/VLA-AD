#!/usr/bin/env bash
set -euo pipefail
engine_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$engine_root"
if [[ $# != 4 ]]; then
    printf 'Usage: %s main|stress|vision|policy-main|policy-stress shard_index shard_count worker_count\n' "$0" >&2
    exit 2
fi
mode=$1
shard=$2
shards=$3
workers=$4
execution=(bash src/engine_env.sh src/engine_nuplan.py --parity first --causal --traces --resume
           --shard "$shard" --shards "$shards" --workers "$workers")
case "$mode" in
    policy-main|policy-stress)
        policy=(bash src/engine_env.sh src/engine_policy_campaign.py --seconds 6
                --shard "$shard" --shards "$shards" --workers "$workers"
                --output "results/engine-formal-${mode}-${shard}-of-${shards}")
        if [[ "$mode" == 'policy-main' ]]; then
            policy+=(--manifest inputs/engine-test24-sealed.json)
        else
            policy+=(--manifest inputs/engine-stress-heldout.json --actions keep accelerate brake nuplan_idm_initial)
        fi
        exec "${policy[@]}"
        ;;
    main)
        execution+=(--manifest inputs/engine-test24-sealed.json --seconds 6
                    --actions keep accelerate brake left_nudge nuplan_simple nuplan_log_future nuplan_idm_initial
                    --output "results/engine-formal-main-${shard}-of-${shards}")
        ;;
    stress)
        execution+=(--manifest inputs/engine-stress-heldout.json --seconds 6 --replan
                    --actions keep accelerate brake nuplan_idm_initial
                    --output "results/engine-formal-stress-${shard}-of-${shards}")
        ;;
    vision)
        execution+=(--manifest inputs/native/nuplan-camera-smoke-scenarios.json
                    --submitted inputs/engine-vision-official-all.jsonl --seconds 4
                    --output "results/engine-vision-official-${shard}-of-${shards}")
        ;;
    *)
        printf 'Unknown board %s\n' "$mode" >&2
        exit 2
        ;;
esac
exec "${execution[@]}"
