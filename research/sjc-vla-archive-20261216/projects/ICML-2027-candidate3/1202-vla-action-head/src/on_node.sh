#!/usr/bin/env bash
set -euo pipefail
task_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ "$(hostname)" != dlcapsaa397jh5ti-master-0 ]]; then
    echo "Task requires dlcapsaa397jh5ti-master-0; observed $(hostname)" >&2
    exit 78
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$task_dir/cache/tmp" XDG_CACHE_HOME="$task_dir/cache/xdg" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TORCH_HOME="$task_dir/cache/torch" TRITON_CACHE_DIR="$task_dir/cache/triton" MPLCONFIGDIR="$task_dir/cache/matplotlib"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$MPLCONFIGDIR"
cd "$task_dir"
exec "$@"
