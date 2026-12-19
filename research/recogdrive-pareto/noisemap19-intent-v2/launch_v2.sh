#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export INTENT_CACHE_ROWS="${INTENT_CACHE_ROWS:-256}"
export SLOT=B PG_MICROBATCH=2
unset PYTHONOPTIMIZE
umask 077
: "${LAST:?}" "${RUN_ROOT:?}" "${PILOT82:?}" "${BANK_ROOT:?}" "${NOISE_INPUT:?}" "${ARCHIVE_ROOT:?}"
: "${TRAIN_FEATURES:?}" "${METRIC_ROOT:?}" "${IL_CKPT:?}" "${C2_CKPT:?}"
: "${NUPLAN_MAPS_ROOT:?}" "${OPENSCENE_DATA_ROOT:?}"
[[ $RUN_ROOT = /* && ! -e $RUN_ROOT && -f $LAST/acohort.json && -f $PILOT82/samples.json ]] || {
    echo "Need archived inputs and a fresh absolute RUN_ROOT" >&2
    exit 1
}
[[ ${WORLD_SIZE:-1} -eq 1 && ${LOCAL_RANK:-0} -eq 0 ]] || {
    echo "Run a single process with CUDA_VISIBLE_DEVICES set for this job" >&2
    exit 1
}
python -Bu "$here/train_v2.py" "$@"
