# Source from this folder using the prepared ReCogDrive environment.
set -euo pipefail
umask 077
export R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export P="$(dirname "$R")" G="$(cd "$R/../../.." && pwd)"
export S="$P/noisemap19-intent-sft" RUNNER="$R/launch.sh"
export PYTHONPATH="$R/code:$G:${PYTHONPATH:-}"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 TORCH_COMPILE_DISABLE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NAVSIM_DEVKIT_ROOT="$G" NAVSIM_EXP_ROOT="$P1/exp"
: "${P1:?private work dir}" "${NAV8:?full intent bank}" "${BANK_ROOT:?metadata}" "${TRAIN_FEATURES:?training cache}" "${METRIC_ROOT:?scoring cache}" "${IL_CKPT:?IL weights}" "${FEATURE_LOCAL:?node local scratch}"
mkdir -p "$P1" "$FEATURE_LOCAL"
unset LIMIT PYTHONOPTIMIZE
