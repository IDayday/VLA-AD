#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/environment.sh"
config=$(realpath -e "$1")
shift
folder=$(dirname "$config")
export XDG_CACHE_HOME="${ALPASIM_NATIVE_CACHE_DIR:-$folder/cache}" MPLCONFIGDIR="$folder/cache/matplotlib"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/ppu-cuda-sdk22" PYGAME_HIDE_SUPPORT_PROMPT=1
mkdir -p "$CUDA_CACHE_PATH"
exec "$PY" -B "$HERE/edge_alpasim_actor.py" --config-path "$folder" --config-name "$(basename "$config")" \
    host=127.0.0.1 "output_dir=$folder/driver" "hydra.run.dir=$folder/hydra-driver" "$@"
