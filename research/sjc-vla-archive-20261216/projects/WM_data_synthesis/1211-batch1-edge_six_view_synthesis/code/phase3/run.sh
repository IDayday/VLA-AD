#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
[[ $CUDA_VISIBLE_DEVICES != *,* ]]
root="$PWD/work/phase3-ga2"
export ALPASIM_NATIVE_CACHE_DIR="$root/cache"
mkdir -p "$root/cache"
for scene in "$@"; do
    case "$scene" in R-3|R-4|I-3) ;; *) exit 2 ;; esac
    run="$root/$scene"
    [[ ! -e "$run" ]] || exit 3
    bash code/run_phase2.sh ga2 "data/phase2-nurec/$scene/scene.json" "$run" \
        --modes edge --port-base 28160 > "$run.log" 2>&1
    printf 'COMPLETED %s\n' "$scene"
done
