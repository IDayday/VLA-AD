#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
T=$PWD
B=/mnt/workspace/LoopVLA/1207-batch2-super-navsim-labeling
id=${1:-alp1213-simscale-super-pilot-v1}
args=(--id "$id" --group alp1213-simscale-super-pilot --gpus 16 --cpus 64 --mem-gb 320 --priority 100 --label mode=production --stall-seconds 1800
 --require-status "$T/records/smoke.json=PASS" --require-path /mnt/LLM_weight/alpamayo2/model.safetensors.index.json
 --require-path /mnt/data/navsim/trainval_sensor_blobs/trainval --require-path /mnt/data/simscale/dataset/navsim_logs
 --require-path /mnt/data/simscale/dataset/sensor_blobs --require-path "$B/work/ppu-runtime/bin/python")
for f in "$T"/code/{base.py,entry.sh,label4.py,pool_run.py} "$B"/code/{annotate.py,annotate_prefetch.py,prepare.py,environment.sh} "$B/work/alpamayo2/src/alpamayo2_super/text_tasks.py"; do
 args+=(--code "$f")
done
test -e "$T/records/smoke.json"
/mnt/workspace/compute-pool/bin/pool submit "${args[@]}" -- /bin/bash "{workspace}/Alpamayo/1213-simscale-super-labeling/code/entry.sh" pool_run > "records/$id.submit"
echo "$id"
