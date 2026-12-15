#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
group=$1
shift
cd "$TASK"
if [[ ${B4_SMOKE:-0} == 1 ]]; then
  world=1
else
  world=16
  job=$("$PY" -c 'import json,sys;print(json.load(open("configs/nodes.json"))[sys.argv[1]])' "$group")
  [[ "$(hostname)" == "$job-master-0" ]] || { echo "Incorrect node for $group" >&2; exit 2; }
  export TMPDIR="/dev/shm/alpamayo-b4/$job/ipc"
  mkdir -p "$TMPDIR"
fi
exec "$PY" -B -m torch.distributed.run --standalone --nproc-per-node "$world" --module alpamayo2edge_sft.train_hf --config-path "$TASK/configs" --config-name "$group" hydra.run.dir="$TASK/work/hydra/$group" hydra.output_subdir=null hydra/job_logging=disabled "$@"
