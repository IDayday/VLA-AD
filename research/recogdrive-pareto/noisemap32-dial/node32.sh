#!/usr/bin/env bash
# Persistent node entry. Runtime paths are supplied in a private, untracked file.
set -Eeo pipefail
umask 077
entry_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${1:?private environment file}"
export G="$(cd "$entry_dir/../../.." && pwd)"
export P="$G/research/recogdrive-pareto"
mkdir -p "$OUT32"
exec 9>"$OUT32/node.lock"
flock -n 9
restore_load() { python -B "$RESERVE_ROOT/control.py" load --slot "$RESERVE_SLOT" --wait-seconds 45 >"$OUT32/load-restored.json" 2>&1 || true; }
trap restore_load EXIT
python -B "$RESERVE_ROOT/control.py" pause --slot "$RESERVE_SLOT" --wait-seconds 45 >"$OUT32/load-paused.json"
export R32_DEP="/tmp/r32-runtime-${HOSTNAME}"
mkdir -p "$R32_DEP"
tar xf "$INPUT_ROOT/deps.tar" -C "$R32_DEP"
tar xf "$INPUT_ROOT/peft.tar" -C "$R32_DEP"
tar xf "$INPUT_ROOT/dual19/private/py.tar" -C "$R32_DEP"
export PYTHONPATH="$R32_DEP:$INPUT_ROOT/src:$INPUT_ROOT/b14:$INPUT_ROOT:$INPUT_ROOT/align15:$INPUT_ROOT/road16norm:${PYTHONPATH:-}"
export NAVSIM_DEVKIT_ROOT="$G" NAVSIM_EXP_ROOT="$OUT32/navsim-exp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export TRITON_CACHE_DIR="$OUT32/runtime/triton" TORCHINDUCTOR_CACHE_DIR="$OUT32/runtime/inductor"
unset PYTHONOPTIMIZE
cd "$entry_dir"
python -Bu telemetry32.py --out "$OUT32/device-telemetry.jsonl" &
telemetry_pid=$!
trap 'kill "$telemetry_pid" 2>/dev/null || true; restore_load' EXIT
extra=()
if [[ "$NODE32" != a ]]; then extra+=(--no-cache); fi
bash run.sh all --out "$OUT32" --seed 901931 --arms "$ARMS32" \
  --train-slots '0,1,2,3;4,5,6,7;8,9,10,11' --eval-devices '12,13,14,15' \
  --workers 4 --eval-workers 4 "${extra[@]}"
