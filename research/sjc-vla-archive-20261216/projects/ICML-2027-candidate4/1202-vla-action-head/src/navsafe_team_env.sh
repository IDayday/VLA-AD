#!/usr/bin/env bash
set -euo pipefail
task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
base="$task/runtime/navsafe_senior_ppu"
engine="$base/engine"
pyhome="${NAVSAFE_TEAM_PYHOME:-$base/env}"
stack="$base/env"
[[ -f "$pyhome/.candidate4-complete" && -f "$engine/.candidate4-source-ready" ]]
export NAVSAFE_TEAM_ENGINE="$engine"
export NAVSAFE_TEAM_VLA_PYTHON="$task/src/navsafe_team_python.sh"
cache="${NAVSAFE_WORKER_RUNTIME:-$base/cache/dsw}"
case "$(realpath -m -- "$cache")" in "$base/"*) ;; *) printf '%s\n' 'Cache must stay inside the private candidate4 runtime' >&2; exit 2 ;; esac
mkdir -p "$cache"/{tmp,hf,transformers,modules,torch,xdg,mpl,numba,inductor,triton,extensions,work,db,cuda,exp}
export NAVSAFE_WORKER_RUNTIME="$cache"
export TMPDIR="$cache/tmp" TEMP="$cache/tmp" TMP="$cache/tmp"
export HF_HOME="$cache/hf" HUGGINGFACE_HUB_CACHE="$cache/hf" HF_MODULES_CACHE="$cache/modules"
export TRANSFORMERS_CACHE="$cache/transformers" TORCH_HOME="$cache/torch" XDG_CACHE_HOME="$cache/xdg"
export MPLCONFIGDIR="$cache/mpl" NUMBA_CACHE_DIR="$cache/numba" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export TRITON_CACHE_DIR="$cache/triton" TORCH_EXTENSIONS_DIR="$cache/extensions" CUDA_CACHE_PATH="$cache/cuda"
export NAVSAFE_WORK="$cache/work" NAVSAFE_LOCAL_DB="$cache/db" NAVSIM_EXP_ROOT="$cache/exp"
export NAVSAFE_HARMONIZER_CACHE="$cache/torch"
export OPENSCENE_DATA_ROOT=/mnt/data/navsim NUPLAN_MAPS_ROOT=/mnt/data/navsim/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHOME="$pyhome"
extension=/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/runtime/site_extensions_v1
export PYTHONPATH="$engine/vendor:$engine:$engine/deps/py123d:$engine/deps/site:$engine/NavSafe-infty:$task/src:$extension"
export PPU_SDK="$stack/ppu" PPU_HOME="$stack/ppu" PPU_PATH="$stack/ppu"
export CUDA_HOME="$stack/ppu/CUDA_SDK" CUDA_PATH="$stack/ppu/CUDA_SDK" CUDA_SDK="$stack/ppu/CUDA_SDK"
export CUDA_TOOLKIT_ROOT="$CUDA_HOME" CUDNN_HOME="$CUDA_HOME"
export CPATH="$stack/ppu/include:$stack/ppu/cuda-include"
export CPLUS_INCLUDE_PATH="$CPATH" TRITON_LIBCUDA_PATH="$stack/native/lib"
export LIBRARY_PATH="$stack/native/lib:$stack/ppu/lib"
export PATH="$stack/ppu/cuda-bin:$stack/ppu/bin:$PATH"
# Retain only host device-runtime roots, without Python 3.12 or arbitrary inherited overlays.
export LD_LIBRARY_PATH="$pyhome/lib/python3.10/site-packages/torch/lib:$pyhome/lib:$pyhome:$stack/native/lib:$stack/ppu/lib:$stack/native"
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT NAVSAFE_VLA_EXTRA_PYTHONPATH NAVSAFE_VLA_GPU
export NAVSAFE_TEAM_PY310="$pyhome/bin/python3.10"
