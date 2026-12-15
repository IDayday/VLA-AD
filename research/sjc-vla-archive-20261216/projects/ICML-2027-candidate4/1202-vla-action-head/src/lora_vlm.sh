#!/usr/bin/env bash
set -euo pipefail
dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
trainer="${LORA_VLM_PYTHON:-python}"
case "${1:-}" in
  prepare) shift; exec "$trainer" -u -B "$dir/lora_vlm_data.py" "$@" ;;
  freeze) exec "$trainer" -u -B "$dir/lora_vlm_train.py" "$@" ;;
  single) shift; exec "$trainer" -u -B "$dir/lora_vlm_train.py" train "$@" ;;
  launch) shift; exec "$trainer" -u -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=16 "$dir/lora_vlm_train.py" train "$@" ;;
  *) echo "Usage: $0 prepare|freeze|single|launch [arguments]" >&2; exit 2 ;;
esac
