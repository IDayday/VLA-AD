#!/bin/bash
set -euo pipefail
opt=$(cd "$(dirname "$0")/.." && pwd)
source "$opt/../code/environment.sh"
g=$1
cd "$TASK"
job=$("$PY" -c 'import json,sys;print(json.load(open("configs/nodes.json"))[sys.argv[1]])' "$g")
[[ "$(hostname)" == "$job-master-0" ]]
export PYTHONPATH="$opt/code:$PYTHONPATH" B4_CACHE_GROUP="$g-r3" TMPDIR="/dev/shm/alpamayo-b4/$job/ipc" HYDRA_FULL_ERROR=1
mkdir -p "$TMPDIR" "$opt/records/hits"
set +e
"$PY" -B -m torch.distributed.run --standalone --nproc-per-node 16 --module alpamayo2edge_sft.train_hf --config-path "$opt/config" --config-name "$g" hydra.run.dir="$TASK/work/hydra/$g-r3" hydra.output_subdir=null hydra/job_logging=disabled > "$TASK/records/$COMPUTE_POOL_TASK/train.log" 2>&1
rc=$?
if (( rc!=0 )); then
    /mnt/workspace/compute-pool/bin/pool node drain "$job-master-0" > "$TASK/records/$COMPUTE_POOL_TASK/failed-node-drain.log" 2>&1
fi
exit "$rc"
