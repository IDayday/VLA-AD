#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=$1
shift
for name in "$@";do
    if [[ -s "$OUT/$name/pool.json" ]];then continue;fi
    tier=${name%_*}
    arm=${name##*_}
    case "$arm" in
        plain) refs=();;
        flat) refs=();if [[ "$tier" = P ]];then refs=(P_plain);fi;;
        pair) refs=("${tier}_flat");;
        intent) refs=("${tier}_pair" "${tier}_flat");;
        id|sham) refs=("${tier}_intent" "${tier}_pair" "${tier}_flat");;
        *) exit 2;;
    esac
    args=()
    for ref in "${refs[@]}";do args+=(--other "$OUT/$ref");done
    for ref in "$name" "${refs[@]}";do
        until [[ -s "$OUT/$ref.status" ]];do sleep 5;done
        test "$(cat "$OUT/$ref.status")" = 0
    done
    bash run.sh pool "$name" "${args[@]}"
done
