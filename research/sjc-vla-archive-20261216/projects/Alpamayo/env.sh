# Source this file in Bash to use the project's shared evaluation tools.
export ALPAMAYO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ALPASIM_WORK_DIR="${ALPASIM_WORK_DIR:-$ALPAMAYO_ROOT/work}"
export ALPASIM_SCENE_DIR="${ALPASIM_SCENE_DIR:-/mnt/data/alpasim/datasets/NuRec-26.01/all-usdzs}"
export PYTHONDONTWRITEBYTECODE=1
export ALPASIM_ROOT="$ALPAMAYO_ROOT/public/alpasim"
export UV_PROJECT_ENVIRONMENT="$ALPAMAYO_ROOT/public/envs/alpasim-common"
export UV_PYTHON_INSTALL_DIR="$ALPAMAYO_ROOT/public/tools/python"
export UV_PYTHON_BIN_DIR="$ALPAMAYO_ROOT/public/tools"
export UV_CACHE_DIR="$ALPAMAYO_ROOT/work/cache/uv"
export UV_LINK_MODE=copy
export PIP_CACHE_DIR="$ALPAMAYO_ROOT/work/cache/pip"
export HF_HOME="$ALPAMAYO_ROOT/work/cache/hf"
export HF_HUB_CACHE="$ALPAMAYO_ROOT/public/models/hf/hub"
export HF_TOKEN_PATH="/mnt/workspace/.secrets/huggingface/token"
export DOCKER_CONFIG="$ALPAMAYO_ROOT/work/private/docker"
export XDG_CACHE_HOME="$ALPAMAYO_ROOT/work/cache"
export MPLCONFIGDIR="$ALPAMAYO_ROOT/work/cache/matplotlib"
export CARGO_HOME="$ALPAMAYO_ROOT/public/tools/cargo"
export RUSTUP_HOME="$ALPAMAYO_ROOT/public/tools/rustup"
export TMPDIR="$ALPAMAYO_ROOT/work/tmp"
export PYTHONPYCACHEPREFIX="$ALPAMAYO_ROOT/work/cache/pycache"
for _alpa_dir in "$CARGO_HOME/bin" "$ALPAMAYO_ROOT/public/tools" "$UV_PROJECT_ENVIRONMENT/bin"; do
    case ":$PATH:" in
        *":$_alpa_dir:"*) ;;
        *) PATH="$_alpa_dir:$PATH" ;;
    esac
done
export PATH
unset _alpa_dir
