#!/usr/bin/env bash
# All stages use run.sh from the fixed source tree. Stages are safe to resume after a clean exit.
set -euo pipefail
action=$1
shift
for tag in "$@";do
    root="$OUT/$tag"
    tier=${tag%_*}
    case "${tag##*_}" in
        plain) refs=();;
        flat) refs=();if [[ "$tier" = P ]];then refs=(P_plain);fi;;
        pair) refs=("${tier}_flat");;
        intent) refs=("${tier}_pair" "${tier}_flat");;
        sham|id) refs=("${tier}_intent" "${tier}_pair" "${tier}_flat");;
        *) exit 2;;
    esac
    case "$action" in
    generate)
        until [[ -s "$OUT/$tag.status" ]];do sleep 5;done
        test "$(cat "$OUT/$tag.status")" = 0
        test "$(cat "$OUT/testlive.status")" = 0
        echo "$tag generate $(date -u)"
        jobs=()
        for rank in {0..15};do
            if [[ ! -s "$root/live16/part-$rank.npz" ]];then
                CUDA_VISIBLE_DEVICES="$rank" bash run.sh generate "$tag" --rank "$rank" --world 16 > "$root/generation-$rank.log" 2>&1 &
                jobs+=($!)
            fi
        done
        rc=0
        for p in "${jobs[@]}";do wait "$p"||rc=1;done
        test "$rc" = 0
        touch "$root/ready"
        echo "$tag generated $(date -u)";;
    score)
        until [[ -f "$root/ready" ]];do sleep 5;done
        if [[ ! -s "$root/live16/report.json" ]]; then
            bash run.sh score "$tag" --workers 14
        fi
        touch "$root/scored";;
    compare)
        args=()
        for ref in "${refs[@]}";do args+=(--other "$OUT/$ref");done
        for ref in "$tag" "${refs[@]}";do
            until [[ -e "$OUT/$ref/scored" && -s "$OUT/$ref/pool.json" ]];do sleep 6;done
        done
        if [[ ! -s "$root/actual-16.json" ]];then
            CUDA_VISIBLE_DEVICES='' bash run.sh compare "$tag" "${args[@]}"
        fi;;
    *) exit 2;;
    esac
done
