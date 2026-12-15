#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
project="${QWEN_DRIVE_RECOG_ROOT:-/mnt/workspace/ReCogDrive}"
sources="$project/1104-hugsim_core_workflow_evaluation/vendor"
build="$task/work/hugsim-sdk20"
python="$task/work/env/bin/python"
export CUDA_HOME="${CUDA_HOME:-/usr/local/PPU_SDK/CUDA_SDK}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}" MAX_JOBS="${MAX_JOBS:-4}"
mkdir -p "$build/src/gsplat" "$build/src/simple-knn" "$build/native"
knn="$sources/HUGSIM-62c690d39fd90020e68a196bd8bcc1c4d4191f2e/submodules/simple-knn"
if [[ ! -f "$build/src/simple-knn/setup.py" ]]; then
    tar -C "$knn" --exclude=.git --exclude=build -cf - . | tar -C "$build/src/simple-knn" -xf -
fi
if [[ ! -f "$build/src/gsplat/setup.py" ]]; then
    cp -a "$sources/HUGSIM_splat/setup.py" "$sources/HUGSIM_splat/gsplat" "$build/src/gsplat/"
fi
cd "$build/src/simple-knn"
if ! rg -q '^#include <cfloat>' simple_knn.cu; then
    sed -i '1i#include <cfloat>' simple_knn.cu
fi
"$python" -B setup.py build_ext --build-lib "$build/native"
printf '%s\n' '"""HUGSIM simple-knn binding for the local SDK."""' > "$build/native/simple_knn/__init__.py"
cd "$build/src/gsplat"
"$python" -B setup.py build_py --build-lib "$build/native" build_ext --build-lib "$build/native"
PYTHONPATH="$build/native:$PYTHONPATH" "$python" -B - <<'PY'
import torch
import gsplat.csrc
import gsplat.csrc_legacy
from simple_knn._C import distCUDA2

g = torch.Generator(device="cuda").manual_seed(7)
distances = distCUDA2(torch.rand((64, 3), device="cuda", generator=g))
assert distances.shape == (64,) and distances.isfinite().all().item()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
PY
