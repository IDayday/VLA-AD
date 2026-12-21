#!/usr/bin/env bash
set -euo pipefail
test -s "$OUT/verified-8.json"
python -c 'import json,os;assert json.load(open(os.environ["OUT"]+"/verified-8.json"))["verified"]'
jobs=()
for card in {0..15};do
 rank=$((card+$1))
 CUDA_VISIBLE_DEVICES="$card" bash run.sh fresh generate --limit 16384 --world 32 --rank "$rank" >"$OUT/fresh-$rank.log" 2>&1 &
 jobs+=($!)
done
rc=0
for p in "${jobs[@]}";do wait "$p" || rc=1;done
exit "$rc"
