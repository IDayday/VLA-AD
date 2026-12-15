#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
mode=${1:?training mode required}
config_dir=${2:?configuration directory required}
shift 2
case "$mode" in
    smoke)
        export CUDA_VISIBLE_DEVICES=0
        launch=("$PY" -B -m)
        ;;
    formal|multicard-smoke)
        : "${NODE_RANK:?NODE_RANK required}" "${MASTER_ADDR:?MASTER_ADDR required}" "${MASTER_PORT:?MASTER_PORT required}"
        launch=("$PY" -B -m torch.distributed.run --nnodes=3 --nproc-per-node=16
                --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" --module)
        ;;
    *) exit 2 ;;
esac
entry=alpamayo2edge_sft.train_hf
if [[ -n ${STAGE5_PROFILE_DIR:-} ]]; then entry=profiled_train; fi
exec "${launch[@]}" "$entry" --config-path "$config_dir" --config-name "$mode" \
    "hydra.run.dir=$STAGE5/work/hydra/$mode" hydra.output_subdir=null "$@"
