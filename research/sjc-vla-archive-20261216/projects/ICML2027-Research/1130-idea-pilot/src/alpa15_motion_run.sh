#!/usr/bin/env bash
set -euo pipefail

pilot=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
alpa=/mnt/workspace/Alpamayo
cache="$pilot/env/alpa15-motion"
export XDG_CACHE_HOME="$cache/xdg" XDG_CONFIG_HOME="$cache/config" TMPDIR="$pilot/tmp/alpa15-motion"
export HF_HOME="$cache/hf" HF_HUB_CACHE="$cache/hf/hub" HF_XET_CACHE="$cache/hf/xet"
export HF_ASSETS_CACHE="$cache/hf/assets" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="$cache/matplotlib" NUMBA_CACHE_DIR="$cache/numba" TORCH_HOME="$cache/torch"
export TORCH_EXTENSIONS_DIR="$cache/extensions" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export PYTORCH_KERNEL_CACHE_PATH="$cache/kernels" TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$alpa/public/tools/alpamayo1-5/src:$alpa/public/tools/alpamayo2-edge/src:$cache/compat"
mkdir -p -- "$TMPDIR" "$HF_HUB_CACHE" "$MPLCONFIGDIR" "$cache/compat"
exec 9>"$HF_HUB_CACHE/.processor-copy.lock"
flock 9
# The installed Transformers and SciPy need newer regex and NumPy than the
# current base image. Reuse the two compatible CPython 3.12 wheels.
qwen_site=/mnt/workspace/Qwen-Drive/1125-qwen_drive_integration/work/env/lib/python3.12/site-packages
for dependency in regex regex-2026.11.24.dist-info numpy numpy.libs numpy-1.26.4.dist-info; do
  if [[ ! -e "$cache/compat/$dependency" ]]; then
    ln -s "$qwen_site/$dependency" "$cache/compat/$dependency"
  fi
done
for processor in models--Qwen--Qwen3-VL-2B-Instruct models--nvidia--Cosmos-Reason2-8B; do
  if [[ ! -e "$HF_HUB_CACHE/$processor" ]]; then
    stage=$(mktemp -d "$HF_HUB_CACHE/.processor.XXXXXX")
    cp -a "$alpa/public/models/hf/hub/$processor/." "$stage/"
    mv -T "$stage" "$HF_HUB_CACHE/$processor"
  fi
done
flock -u 9
exec 9>&-

python="$alpa/public/envs/alpamayo-drivers-ppu22/bin/python"
case "${1:-}" in
  freeze|preflight)
    export CUDA_VISIBLE_DEVICES=''
    exec "$python" -B "$pilot/src/alpa15_motion_inputs.py" "$@" ;;
  sdk-check)
    export CUDA_VISIBLE_DEVICES=''
    exec "$alpa/bin/with-team-weights-readonly" "$python" -B "$pilot/src/alpa15_motion_infer.py" "$@" ;;
  infer)
    [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] || { printf 'Bind one explicitly authorized GPU.\n' >&2; exit 2; }
    exec "$alpa/bin/with-team-weights-readonly" "$python" -B "$pilot/src/alpa15_motion_infer.py" "$@" ;;
  *) exit 2 ;;
esac
