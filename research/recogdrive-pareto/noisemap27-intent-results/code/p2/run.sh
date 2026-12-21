#!/usr/bin/env bash
set -eo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
export P="$G/research/recogdrive-pareto"
export J="$P/noisemap27-intent-policy"
cd "$J"
mkdir -p "$OUT/p2"
source "$here/../live-env.sh"
case "$1" in
collect)
  for rank in {0..15}; do
    CUDA_VISIBLE_DEVICES="$rank" python -Bu "$here/collect.py" "$rank" &
    pids+=($!)
  done
  rc=0
  for pid in "${pids[@]}";do wait "$pid" || rc=1;done
  exit "$rc"
  ;;
score)
  for name in D0 neg;do python -Bu "$here/collect.py" score "$name";done
  ;;
train)
  python -B "$here/budget.py"
  python -B "$here/screen.py"
  for name in D0 neg;do
    for reward in S R;do python -B "$here/study.py" "$name" "$reward";done
  done
  ;;
*) exit 2 ;;
esac
