#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/sft_environment.sh"
stage=$1
output=$2
mode=$3
shift 3
gpu_count=${SFT_GPU_COUNT:-16}
mkdir -p "$output" "$SFT_ROOT/cache/extensions"
# DataLoader exchanges file descriptors through Unix sockets, which CPFS does not support.
ipc_dir=$(mktemp -d /dev/shm/loopvla-super-sft-XXXXXXXX)
trap 'rm -rf -- "$ipc_dir"' EXIT
export TMPDIR="$ipc_dir"
runner=("$SUPER_PY" -B -m torch.distributed.run --standalone --nproc-per-node "$gpu_count" "$SUPER_TASK/code/sft_train.py" "$stage" "$output")
if [[ $mode == smoke ]]; then
    "${runner[@]}" --smoke --stop-after 1 "$@"
    "${runner[@]}" --smoke --resume "$output/checkpoint-01" "$@"
elif [[ $mode == full ]]; then
    "${runner[@]}" "$@"
else
    printf '%s\n' "Unknown SFT launch mode $mode" >&2
    exit 2
fi
