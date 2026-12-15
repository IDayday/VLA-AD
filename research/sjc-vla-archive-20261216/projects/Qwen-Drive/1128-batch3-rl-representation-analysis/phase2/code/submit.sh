#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/../.."
task="$PWD"
pool="$(cd ../.. && pwd)/compute-pool/bin/pool"
mode="$1"
case "$mode" in
    gate) dependency="$task/phase2/work/dsw/acceptance.json"; priority=8 ;;
    formal) dependency="$task/phase2/work/gate/acceptance.json"; priority=10 ;;
    *) exit 2 ;;
esac
"$pool" submit --id "qwen1128-b3-p2-$mode" --group qwen1128-b3-p2 --gpus 16 \
  --cpus 64 --mem-gb 180 --priority "$priority" --timeout-seconds 2400 \
  --label mode=production --cwd "$task" \
  --require-path /usr/local/PPU_SDK/CUDA_SDK/targets/x86_64-linux/lib/libcudart.so.12.9.37 \
  --require-status "$dependency=accepted" --code "$task/code/prepare.py" \
  --code "$task/../1126-batch1-baseline/code/audit.py" --code "$task/phase2/code/capture_layers.py" \
  --env "QWEN_DRIVE_RUN_CACHE=$task/phase2/work/runtime" -- \
  "$task/../1125-qwen_drive_integration/code/run_model.sh" "$task/phase2/code/capture_layers.py" "$mode"
