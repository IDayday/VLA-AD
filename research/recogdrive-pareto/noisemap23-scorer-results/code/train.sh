#!/usr/bin/env bash
set -euo pipefail
name=$1
export CUDA_VISIBLE_DEVICES="$2" NPROC=1
shift 2
export PYTHONPATH="$OUT/observe:${PYTHONPATH:-}"
test "$(cat "$OUT/smoke.status")" = 0
time bash run.sh fit "$name" --workers 2 "$@"
