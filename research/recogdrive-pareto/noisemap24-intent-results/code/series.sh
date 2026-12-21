#!/usr/bin/env bash
# One device per seed/arm fit. Explicit card IDs are local to the node.
set -euo pipefail
seed=$1
offset=$2
prefix=D
if [[ "$seed" != 19 ]];then prefix="D$seed";fi
until [[ -s "$OUT/verifyall.status" ]];do sleep 8;done
test "$(cat "$OUT/verifyall.status")" = 0
jobs=()
for arm in flat pair intent;do
    tag="${prefix}_$arm"
    test ! -e "$OUT/$tag"
    (
       set +e
       date -u
       bash "$OUT/train.sh" "$tag" "$offset" dense "$arm" "$seed"
       rc=$?
       date -u
       echo "$rc" > "$OUT/$tag.status"
       exit "$rc"
    ) >"$OUT/$tag.log" 2>&1 &
    jobs+=($!)
    offset=$((offset+4))
done
rc=0
for pid in "${jobs[@]}";do wait "$pid"||rc=1;done
exit "$rc"
