#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
mode=$1
shift
launcher=("$PY" -B)
config_dir="$STAGE/configs"
config_name=coc
case "$mode" in
  smoke)
    export CUDA_VISIBLE_DEVICES=0
    output=$1
    shift
    launcher+=(-m)
    options=("paths.output_dir=$output" model.audit_isolation=true trainer.max_steps=2
      trainer.warmup_steps=0 trainer.gradient_accumulation_steps=1 trainer.dataloader_num_workers=0
      trainer.save_strategy=steps trainer.save_steps=2 data.train_dataset.limit=16)
    ;;
  formal|plain)
    export TMPDIR="/dev/shm/edge-navsim-1210-coc-$$"
    mkdir -p "$TMPDIR"
    trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
    launcher+=(-m torch.distributed.run --standalone --nproc-per-node 16 --module)
    options=()
    if [[ $mode == plain ]]; then
      config_dir="$TASK/configs"
      config_name=joint
    fi
    ;;
  *) exit 2 ;;
esac
cd "$STAGE"
"${launcher[@]}" alpamayo2edge_sft.train_hf --config-path "$config_dir" --config-name "$config_name" \
  "hydra.run.dir=$STAGE/work/hydra/$mode" hydra.output_subdir=null "${options[@]}" "$@"
