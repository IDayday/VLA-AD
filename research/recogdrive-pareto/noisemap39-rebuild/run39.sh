#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${R39_ENV:?provide the independent private R39 environment}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NAVSIM_EXP_ROOT="$OUT39/private/runtime/${HOSTNAME:-node}"
export PYTHONPATH="$here:$R39_SIM_DEPS:$R39_NAVSIM_SOURCE:$R39_NAVSIM_SOURCE/research/recogdrive-pareto/code/noisemap19:$R39_NAVSIM_SOURCE/research/recogdrive-pareto/noisemap33-replay:${PYTHONPATH:-}"
case "${1:-}" in
  states)
    export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
    exec python -Bu "$here/states39.py" --labels "$LABEL_ROOT" --bank "$BANK_ROOT" \
      --metrics "$R39_METRICS" --out "$OUT39" --workers 8
    ;;
  controls)
    export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
    export PYTHONPATH="$R39_EDGE_SOURCE/src:$PYTHONPATH"
    exec python -Bu "$here/controls39.py" --out "$OUT39" --bank "$BANK_ROOT" \
      --model "$R39_EDGE_MODEL" --metrics "$R39_METRICS" --observation-packs "$R39_OBSERVATION_PACKS" --workers 8
    ;;
  stage)
    exec python -Bu "$here/stage39.py"
    ;;
  rl-stage)
    exec python -Bu "$here/rl_stage39.py"
    ;;
  sft|rl|final)
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
    export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
    export HF_HOME="$OUT39/private/hf" XDG_CACHE_HOME="$OUT39/private/cache"
    export TRITON_CACHE_DIR="$OUT39/private/triton/${HOSTNAME}" TORCHINDUCTOR_CACHE_DIR="$OUT39/private/inductor/${HOSTNAME}"
    export PYTHONPATH="$here:$R39_MODEL_DEPS:$R39_EDGE_SOURCE/src:$R39_SFT_SOURCE/recipes:$R39_SFT_SOURCE/src:$R39_OBSERVATION_CODE:$R39_CAMERA_CODE:$R39_EXTRA_SITE:$PYTHONPATH"
    if [[ "$1" == final ]]; then
      exec python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=16 "$here/final39.py"
    fi
    resume=()
    if [[ "$1" == rl ]]; then
      source_checkpoint=$(python -c 'import json,os,pathlib; print(json.loads((pathlib.Path(os.environ["OUT39"])/"private/rl-source.json").read_text())["checkpoint"])')
      if [[ -e "$OUT39/private/rl-last-checkpoint.json" ]]; then
        checkpoint=$(python -c 'import json,os,pathlib; print(json.loads((pathlib.Path(os.environ["OUT39"])/"private/rl-last-checkpoint.json").read_text())["checkpoint"])')
        resume=(--resume "$checkpoint")
      fi
      exec python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=16 \
        "$here/rl39.py" --out "$OUT39" --source "$source_checkpoint" --observation-packs "$R39_OBSERVATION_PACKS" \
        --bank "$BANK_ROOT" --metrics "$R39_METRICS" "${resume[@]}"
    fi
    if [[ -e "$OUT39/private/sft-last-checkpoint.json" ]]; then
      checkpoint=$(python -c 'import json,os,pathlib; print(json.loads((pathlib.Path(os.environ["OUT39"])/"private/sft-last-checkpoint.json").read_text())["checkpoint"])')
      resume=(--resume "$checkpoint")
    fi
    exec python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=16 \
      "$here/train39.py" --out "$OUT39" --model "$R39_EDGE_MODEL" --observation-packs "$R39_OBSERVATION_PACKS" \
      --bank "$BANK_ROOT" --metrics "$R39_METRICS" "${resume[@]}"
    ;;
  *) echo 'usage: R39_ENV=private-environment bash run39.sh states|controls|stage|sft|rl-stage|rl|final' >&2; exit 2 ;;
esac
