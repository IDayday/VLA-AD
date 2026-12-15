#!/bin/bash
set -euo pipefail
p=work/phase3/demo
exec 8>"$p/.lock"
flock -n 8
bash code/run.sh phase3/demo
export CUDA_VISIBLE_DEVICES=0
bash code/run.sh render_node "$p/episodes.jsonl" "$p/run" --episodes --validate-inputs
bash code/run.sh render_shard "$p/episodes.jsonl" "$p/run/rendered" --episodes --steps 18 --seed 1212 >"$p/render.log" 2>&1
bash code/run.sh batch_edits collect "$p/plan.json" --package --workers 1
bash code/run.sh edge_acceptance "$p/train/index" "$p/edge.json" --examples 1 >"$p/edge.log" 2>&1
