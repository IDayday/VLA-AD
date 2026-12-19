#!/bin/bash
# Use with RUNNER set to this file. Reuse the checked Stage 2 code and environment.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$HERE/code:$R/code:$G:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES=$1
port=$2
shift 2
exec torchrun --nproc_per_node=8 --nnodes=1 --master_addr=127.0.0.1 --master_port="$port" "$HERE/code/train.py" "$@"
