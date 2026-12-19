#!/bin/bash
set -euo pipefail
umask 077
base="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$R/code:$G:$PYTHONPATH"
: "${QROOT:?provide a new private destination}"
test -s "$QROOT/table/manifest.json"
export P1="$QROOT"
folder="$P1/formal/D0-19"
mkdir -p "$folder"
exec 9>>"$P1/active.lock"
flock -n 9
unset QUICK_IL
export CUDA_VISIBLE_DEVICES="${1:?eight local devices}"
export NCCL_DEBUG=WARN
options=()
if test -s "$folder/complete";then exit 0;fi
if test -s "$folder/config.json";then
  test -s "$folder/checkpoints/last.ckpt"
  options=(--resume "$folder/checkpoints/last.ckpt")
fi
exec torchrun --nproc_per_node=8 --nnodes=1 --master_addr=127.0.0.1 --master_port="${2:-29872}" "$base/train_high.py" D0 "$folder" --seed 19 --scale .2 "${options[@]}"
