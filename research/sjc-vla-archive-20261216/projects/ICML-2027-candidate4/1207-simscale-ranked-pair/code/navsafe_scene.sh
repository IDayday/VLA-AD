#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
task=$(realpath "$here/../../1202-vla-action-head")
base="$task/runtime/navsafe_senior_ppu"
work=$(realpath "$here/../runtime/edge-external/navsafe")
if [[ "${1:-}" != --private-mounts ]]; then
  for name in PPU_HOME PPU_PATH PPU_SDK CUDA_HOME CUDA_PATH CUDA_SDK CUDA_TOOLKIT_ROOT CUDNN_HOME TRITON_LIBCUDA_PATH LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH; do
    if [[ -v "$name" ]]; then export "C4_NAVSAFE_ORIGINAL_${name}=${!name}"; fi
  done
  export C4_NAVSAFE_HOST_PATH="$PATH" C4_NAVSAFE_HOST_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
  export EDGE_NAVSAFE_PARENT_MOUNT="$(readlink /proc/self/ns/mnt)"
  exec unshare --user --map-root-user --mount --propagation private "$here/navsafe_scene.sh" --private-mounts "$@"
fi
shift
[[ -n "${EDGE_NAVSAFE_PARENT_MOUNT:-}" && "$(readlink /proc/self/ns/mnt)" != "$EDGE_NAVSAFE_PARENT_MOUNT" ]]
mount --bind /mnt/workspace /mnt/workspace
mount --bind "$work" "$work"
mount -o remount,bind,ro /mnt/workspace
for mount_path in /mnt/zhangt_workspace /mnt/data_and_weight /mnt/yehr_workspace /mnt/data /mnt/LLM_weight /mnt/sjc_workspace; do
  if [[ -d "$mount_path" ]]; then mount --bind "$mount_path" "$mount_path"; mount -o remount,bind,ro "$mount_path"; fi
done
cache="${EDGE_NAVSAFE_CACHE:?}"
[[ "$(realpath -m -- "$cache")" == "$work/"* ]]
engine="$base/engine"
pyhome="$base/env"
[[ -f "$pyhome/.candidate4-complete" && -f "$engine/.candidate4-source-ready" ]]
mkdir -p "$cache"/{tmp,hf,modules,torch,xdg,mpl,numba,inductor,triton,extensions,work,db,cuda,exp}
export NAVSAFE_TEAM_ENGINE="$engine"
export NAVSAFE_WORKER_RUNTIME="$cache"
export TMPDIR="$cache/tmp" TEMP="$cache/tmp" TMP="$cache/tmp"
export HF_HOME="$cache/hf" HUGGINGFACE_HUB_CACHE="$cache/hf" HF_MODULES_CACHE="$cache/modules"
export TORCH_HOME="$cache/torch" XDG_CACHE_HOME="$cache/xdg" MPLCONFIGDIR="$cache/mpl" NUMBA_CACHE_DIR="$cache/numba"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton" TORCH_EXTENSIONS_DIR="$cache/extensions"
export CUDA_CACHE_PATH="$cache/cuda" NAVSAFE_WORK="$cache/work" NAVSAFE_LOCAL_DB="$cache/db" NAVSIM_EXP_ROOT="$cache/exp"
export NAVSAFE_HARMONIZER_CACHE="$cache/torch"
export OPENSCENE_DATA_ROOT=/mnt/data/navsim NUPLAN_MAPS_ROOT=/mnt/data/navsim/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHOME="$pyhome"
extension=/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/runtime/site_extensions_v1
export PYTHONPATH="$engine/vendor:$engine:$engine/deps/py123d:$engine/deps/site:$engine/NavSafe-infty:$task/src:$extension"
export PPU_SDK="$base/env/ppu" PPU_HOME="$base/env/ppu" PPU_PATH="$base/env/ppu"
export CUDA_HOME="$PPU_SDK/CUDA_SDK" CUDA_PATH="$PPU_SDK/CUDA_SDK" CUDA_SDK="$PPU_SDK/CUDA_SDK"
export CUDA_TOOLKIT_ROOT="$CUDA_HOME" CUDNN_HOME="$CUDA_HOME"
export CPATH="$PPU_SDK/include:$PPU_SDK/cuda-include" CPLUS_INCLUDE_PATH="$PPU_SDK/include:$PPU_SDK/cuda-include"
export TRITON_LIBCUDA_PATH="$pyhome/native/lib" LIBRARY_PATH="$pyhome/native/lib:$PPU_SDK/lib"
export PATH="$PPU_SDK/cuda-bin:$PPU_SDK/bin:$PATH"
export LD_LIBRARY_PATH="$pyhome/lib/python3.10/site-packages/torch/lib:$pyhome/lib:$pyhome:$pyhome/native/lib:$PPU_SDK/lib:$pyhome/native"
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT NAVSAFE_VLA_EXTRA_PYTHONPATH NAVSAFE_VLA_GPU
exec "$pyhome/bin/python3.10" -B -u "$here/navsafe_scene_adapter.py" "$@"
