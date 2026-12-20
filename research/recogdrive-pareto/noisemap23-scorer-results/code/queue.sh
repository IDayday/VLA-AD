#!/usr/bin/env bash
# On each host, supply distinct trained tags. A single tag uses local WORLD accelerators.
set -euo pipefail
wait_for_fit() {
    until [[ -s "$OUT/$1.status" ]];do sleep 6;done
    [[ $(cat "$OUT/$1.status") == 0 && -s "$OUT/$1/fit.json" ]]
}
for tag in "$@";do
    wait_for_fit "$tag"
    echo "Start $tag $(date -u)"
    bash "$OUT/eval.sh" score "$tag" >"$OUT/$tag/score.log" 2>&1 &
    scoring=$!
    ret=0
    bash "$OUT/eval.sh" generate "$tag" >"$OUT/$tag/generate.log" 2>&1 || ret=$?
    echo "$ret" > "$OUT/gen-$tag.status"
    wait "$scoring"
    test "$ret" = 0
    echo "Scored $tag $(date -u)"
    touch "$OUT/$tag/scored"
done
