#!/usr/bin/env bash
# Print the independent Qwen formal DAG. Pass --submit only from the authorized parent task.
set -euo pipefail
[[ $# -le 1 ]] || exit 2
submit=${1:-}
[[ -z $submit || $submit == --submit ]] || exit 2
task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
pool=/mnt/workspace/compute-pool/bin/pool
prefix=c4-1202-qwen-final
code=(
    "$task/src/qwen_final_dlc.sh" "$task/src/qwen_final_evaluation.py" "$task/src/qwen_final_score.py"
    "$task/src/qwen_final_report.py" "$task/src/infer_policies.py" "$task/src/score_policies.py"
    "$task/src/score_navsim.py" "$task/src/score_candidates.py" "$task/src/score_pack.py"
    "$task/src/qwen_backbone.py" "$task/src/qwen_backbone_pack.py" "$task/src/continuous.py"
    "$task/src/direct_actor.py" "$task/config/qwen-backbone-scratch.json" "$task/config/qwen-backbone-grid.json"
    "$task/config/qwen-backbone-warm.json" "$task/src/node.py"
)
common=()
for file in "${code[@]}"; do common+=(--code "$file"); done
queue() {
    local id=$1 cards=$2 cpus=$3 mem=$4 stage=$5 parameter=$6
    shift 6
    local specs=()
    for dep in "$@"; do specs+=(--after "$dep"); done
    local call=("$pool" submit --id "$prefix-$id" --group c4-vla1202 --priority 1
        --cwd "$task" --gpus "$cards" --cpus "$cpus" --mem-gb "$mem"
        --require-path /dev/shm/icml-candidate4-1202-action-head
        "${specs[@]}" "${common[@]}"
        -- '{python}' -B "$task/src/node.py" run env 'QWEN_FINAL_PYTHON={python}' bash "$task/src/qwen_final_dlc.sh" "$stage")
    if [[ -n $parameter ]]; then call+=("$parameter"); fi
    if [[ $submit == --submit ]]; then
        "${call[@]}"
    else
        printf '%q ' "${call[@]}"
        printf '\n'
    fi
}
queue freeze-scratch 0 6 50 freeze scratch c4-1202-qwen-tune-scratch
queue freeze-grid 0 6 50 freeze grid c4-1202-qwen-tune-grid
queue infer-test 16 34 150 infer TEST "$prefix-freeze-scratch" "$prefix-freeze-grid" c4-1202-qwen-corpus
queue infer-navhard 16 34 150 infer NAVHARD "$prefix-freeze-scratch" "$prefix-freeze-grid" c4-1202-qwen-corpus
queue score-v1 0 42 180 score v1 "$prefix-infer-test"
queue score-v2 0 42 180 score v2 "$prefix-infer-test"
queue score-navhard 0 42 220 score navhard "$prefix-infer-navhard"
queue report 0 6 80 report '' "$prefix-score-v1" "$prefix-score-v2" "$prefix-score-navhard"
