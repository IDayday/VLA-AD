#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
mode=$1
shift
launcher=("$PY" -B)
case "$mode" in
  smoke)
    export CUDA_VISIBLE_DEVICES=0
    output=$1
    shift
    options=("paths.output_dir=$output" model.audit_isolation=true trainer.max_steps=2
      trainer.gradient_accumulation_steps=1 trainer.dataloader_num_workers=0
      trainer.save_strategy=steps trainer.save_steps=2 trainer.warmup_steps=0
      data.train_dataset.limit=16)
    ;;
  formal)
    [[ $(hostname) == dlc1eyurd7t0qa1g-master-0 ]]
    export TMPDIR="/dev/shm/edge-navsim-1210-$$"
    mkdir -p "$TMPDIR"
    trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
    launcher+=(-m torch.distributed.run --standalone --nproc-per-node 16 --module)
    options=()
    ;;
  *) exit 2 ;;
esac
if [[ $mode == smoke ]]; then launcher+=(-m); fi
cd "$TASK"
"${launcher[@]}" alpamayo2edge_sft.train_hf --config-path "$TASK/configs" --config-name joint \
  "hydra.run.dir=$TASK/work/hydra/$mode" hydra.output_subdir=null \
  "${options[@]}" "$@"
