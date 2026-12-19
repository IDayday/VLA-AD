#!/usr/bin/env bash
# Portable launcher for a reserved, idle 16-device node with dependencies installed.
set -euo pipefail
cd "$(dirname "$0")"
parent="$(cd .. && pwd)"
export PYTHONPATH="$parent/src:$parent/b14:$parent:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PG_MICROBATCH=2
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
unset PYTHONOPTIMIZE
slot=${1:?Specify A or B}
phase=${2:?Specify a phase}
[[ "$slot" =~ ^[AB]$ ]]
: "${IL_CKPT:?}" "${TRAIN_FEATURES:?}" "${METRIC_ROOT:?}"
if [[ $slot == B || $phase == ctrl* ]]; then : "${C2_CKPT:?}"; fi
case "$phase" in
  base1) args=(run.py "$slot" base base1 3192);;
  inv2) args=(run.py "$slot" inverse inv2 2048);;
  native1) export ARM19="$slot"; test -f "inv2/$slot/OK"; args=(transfer19.py "$slot" transfer native1 2048);;
  ctrl1) args=(control19.py "$slot" train ctrl1);;
  ctrl2) args=(later19.py "$slot" train ctrl2);;
  *) exit 2;;
esac
exec 9>"$slot.lock"
flock -n 9
mkdir -p "$phase"
mkdir "$phase/$slot"
exec >"$phase/$slot/node.log" 2>&1
trap 'echo "exit $? $(date -u)"' EXIT
python -Bu -m torch.distributed.run --standalone --nnodes 1 --nproc_per_node 16 --max_restarts 0 "${args[@]}"
touch "$phase/$slot/OK"
