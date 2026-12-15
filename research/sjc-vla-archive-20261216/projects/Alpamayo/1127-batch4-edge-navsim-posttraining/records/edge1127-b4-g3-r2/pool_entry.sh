#!/bin/bash
set -uo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
g=$1
shift
job=$(python3 -B -c 'import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$here/configs/nodes.json" "$g")
[[ "$(hostname)" == "$job-master-0" ]] || exit 2
group_dir="$here/records/$COMPUTE_POOL_TASK"
mkdir -p "$group_dir"
bash "$here/code/train.sh" "$g" "$@" > "$group_dir/train.log" 2>&1
rc=$?
if (( rc!=0 )); then
   # Keep the assigned node available for a corrected attempt. Leave the fill setting intact.
   /mnt/workspace/compute-pool/bin/pool node drain "$job-master-0" > "$group_dir/failed-node-drain.log" 2>&1
fi
exit "$rc"
