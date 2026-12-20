#!/usr/bin/env bash
# Each block uses new, complete weights only. Child calls enforce row and model checks.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CARD:-1}"
ready() {
    for t in "$@";do
        until [[ -s "$OUT/$t.status" ]];do sleep 5;done
        test "$(cat "$OUT/$t.status")" = 0
    done
}
tables() {
    for t in "$@"; do until [[ -f "$OUT/$t/scored" ]];do sleep 5;done;done
    bash "$OUT/eval.sh" compare "$@"
}
case "$1" in
primary)
    ready FullParts FullChain FullScalar MeanParts
    bash "$OUT/eval.sh" cache FullParts MeanParts FullScalar
    bash "$OUT/eval.sh" cache FullChain FullParts FullScalar
    bash "$OUT/eval.sh" pool FullChain FullParts FullScalar MeanParts
    tables FullParts
    tables FullChain FullParts;;
transfer)
    ready Repeat Pre_narrow Pre_wide FullParts
    bash "$OUT/eval.sh" cache Pre_narrow Repeat FullParts
    bash "$OUT/eval.sh" cache Pre_wide Pre_narrow Repeat FullParts
    for t in Repeat Pre_narrow Pre_wide;do
        case "$t" in
            Repeat) refs=(FullParts);;
            Pre_narrow) refs=(Repeat FullParts);;
            Pre_wide) refs=(Pre_narrow Repeat FullParts);;
        esac
        bash "$OUT/eval.sh" pool "$t" "${refs[@]}"
        tables "$t" "${refs[@]}"
    done;;
dense)
    ready Dense FullParts
    bash "$OUT/eval.sh" cache Dense FullParts
    bash "$OUT/eval.sh" pool Dense FullParts
    tables Dense FullParts;;
esac
