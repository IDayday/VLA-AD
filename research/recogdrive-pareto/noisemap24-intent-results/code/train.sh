#!/usr/bin/env bash
set -euo pipefail
tag=$1;card=$2;tier=$3;arm=$4;seed=$5
export CUDA_VISIBLE_DEVICES="$card" PYTHONPATH="$OUT/observe:${PYTHONPATH:-}"
test "$(cat "$OUT/smoke.status")" = 0
if [[ $tier == dense ]];then
 python -c 'import json,os;assert json.load(open(os.environ["OUT"]+"/verified-16384.json"))["verified"]'
fi
time bash run.sh fit "$tag" --tier "$tier" --arm "$arm" --seed "$seed" --workers 4
