#!/usr/bin/env bash
# One fit per process with fixed seed and batch order.
set -euo pipefail
seed=$1
shift
pids=()
for item in "$@"; do
  arm=${item%:*}
  gpu=${item##*:}
  tag="J${seed}_$arm"
  test ! -e "$OUT/$tag"
  (
    trap 'echo $? > "$OUT/$tag.status"' EXIT
    export CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$OUT/observe:${PYTHONPATH:-}"
    date -u
    time bash run.sh fit "$arm" "$seed"
    date -u
  ) >"$OUT/fit-$seed-$arm.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit "$rc"
