# Source from the task root for deployment checks.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
R="$HERE/stage/runtime"
WE="$HERE/original/WorldEngine"
A=/mnt/workspace/Alpamayo/1121-first-baselines/work
export WORLDENGINE_ROOT="$WE" NUPLAN_MAPS_ROOT=/mnt/data/navsim/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export PYTHONPATH="$R/deps:$A/navsim/deps:$A/hugsim/runtime/deps:$A/hugsim/runtime/native:$WE/projects/SimEngine:$WE/projects/BWM:/mnt/yehr_workspace/DrivoR/nuplan-devkit"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PIP_CACHE_DIR="$HERE/work/pip" TMPDIR="$HERE/tmp" HF_HOME="$HERE/work/hf" XDG_CACHE_HOME="$HERE/work/cache" CUDA_CACHE_PATH="$HERE/work/cuda" TORCH_EXTENSIONS_DIR="$HERE/work/torch" MPLCONFIGDIR="$HERE/work/mpl" NUMBA_CACHE_DIR="$HERE/work/numba"
