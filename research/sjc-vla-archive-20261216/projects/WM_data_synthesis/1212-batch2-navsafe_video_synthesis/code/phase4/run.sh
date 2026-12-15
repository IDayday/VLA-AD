#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /usr/local/PPU_SDK/envsetup.sh ppu
runtime=/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python
export PYTHONPATH="$PWD/code/phase4" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HOME="$PWD/work/phase4/cache/hf"
export XDG_CACHE_HOME="$PWD/work/phase4/cache" TORCH_HOME="$PWD/work/phase4/cache/torch"
export TMPDIR="$PWD/work/phase4/tmp" MPLCONFIGDIR="$PWD/work/phase4/cache/mpl"
mkdir -p "$TMPDIR"
script="$1"
shift
if [[ "$script" == super_probe ]]; then
  super_root=/mnt/workspace/LoopVLA/1207-batch2-super-navsim-labeling/work
  runtime="$super_root/ppu-runtime/bin/python"
  export PYTHONPATH="$PYTHONPATH:$super_root/deps:$super_root/alpamayo2/src"
fi
exec "$runtime" -B -u "code/phase4/$script.py" "$@"
