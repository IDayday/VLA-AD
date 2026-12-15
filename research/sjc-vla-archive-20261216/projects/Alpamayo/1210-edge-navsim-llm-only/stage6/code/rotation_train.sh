#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/rotation_environment.sh"
mode=${1:?training mode required}
config_dir=${2:?configuration directory required}
shift 2
export STAGE5_PROFILE_DIR="${STAGE5_PROFILE_DIR:-$config_dir/../timing}"
case "$mode" in
    smoke)
        export CUDA_VISIBLE_DEVICES=0
        launch=("$PY" -B -m)
        ;;
    formal|multicard-smoke)
        if [[ ${STAGE6_NNODES:-3} = 1 ]]; then
            launch=("$PY" -B -m torch.distributed.run --standalone --nproc-per-node=16 --module)
        else
            : "${NODE_RANK:?}" "${MASTER_ADDR:?}" "${MASTER_PORT:?}"
            launch=("$PY" -B -m torch.distributed.run --nnodes=3 --nproc-per-node=16
                    --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" --module)
        fi
        ;;
    *) exit 2 ;;
esac
exec "${launch[@]}" adaptive_train_v2 --config-path "$config_dir" --config-name "$mode" \
    "hydra.run.dir=$config_dir/hydra" hydra.output_subdir=null "$@"
