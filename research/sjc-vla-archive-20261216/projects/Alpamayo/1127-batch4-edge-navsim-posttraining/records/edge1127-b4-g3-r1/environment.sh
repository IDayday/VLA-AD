TASK=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROJECT=$(dirname "$TASK")
RECIPE="$TASK/vendor/alpamayo-recipes-622f9d23ff9e4961ba8c6aac71367776cdf6b016"
EDGE="$TASK/vendor/alpamayo2-edge-02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e"
OPTICS="$PROJECT/1126-edge-single-85/checkpoints/v023-stock-rig-motion/policy"
PY="$TASK/work/ppu-venv/bin/python"
export PYTHONPATH="$TASK/code:$RECIPE/recipes:$RECIPE/src:$EDGE/src:$OPTICS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE="$PROJECT/public/models/hf/hub" WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HOME="$TASK/work/cache/hf" XDG_CACHE_HOME="$TASK/work/cache" TMPDIR="$TASK/work/tmp" MPLCONFIGDIR="$TASK/work/cache/mpl"
