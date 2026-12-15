#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
cd "$TASK"
group=$1
attempt=$2
exec "$PY" -B -m alpamayo2edge_sft.train_hf --config-path "$TASK/configs" --config-name "$group" paths.output_dir="$TASK/runs/smoke-$group-$attempt" trainer.max_steps=2 trainer.warmup_steps=0 trainer.gradient_accumulation_steps=1 trainer.save_strategy=no trainer.eval_strategy=no trainer.dataloader_num_workers=0 hydra.run.dir="$TASK/work/hydra/dsw" hydra.output_subdir=null hydra/job_logging=disabled
