#!/usr/bin/env bash
# Run from noisemap23-scorer after the required fits. Set OUT as in SERVER_CODEX.
set -euo pipefail
stage=$1; tag=$2;shift 2
other=()
for ref in "$@";do other+=(--other "$OUT/$ref");done
case "$stage" in
cache|pool)
    if [[ ! -s "$OUT/$tag/$stage.json" ]];then
        bash run.sh "$stage" "$tag" "${other[@]}"
    fi;;
generate)
    for k in 1 16;do
        d="$OUT/$tag/live$k"
        workers=()
        for ((rank=0;rank<${WORLD:-16};rank++));do
            if [[ -s "$d/part-$rank.npz" ]];then continue;fi
            CUDA_VISIBLE_DEVICES="$rank" bash run.sh generate "$tag" "$k" --world "${WORLD:-16}" --rank "$rank" >"$OUT/$tag/gen-$k-$rank.log" 2>&1 &
            workers+=($!)
        done
        rc=0;for pid in "${workers[@]}";do wait "$pid"||rc=1;done;test "$rc" = 0
        touch "$OUT/$tag/ready-$k"
    done;;
score)
    for k in 1 16;do
        d="$OUT/$tag/live$k"
        until [[ -f "$OUT/$tag/ready-$k" ]];do
            if [[ -s "$OUT/gen-$tag.status" ]];then exit 1;fi
            sleep 4
        done
        if [[ ! -s "$d/report.json" ]];then bash run.sh score "$tag" "$k" --workers 14;fi
    done;;
compare)
    for k in 1 16;do
        if [[ ! -s "$OUT/$tag/actual-$k.json" ]];then
            bash run.sh compare "$tag" "$k" "${other[@]}"
        fi
    done;;
*) exit 2;;
esac
