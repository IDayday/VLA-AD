#!/usr/bin/env bash
# Run with bash. All new data stays under a fresh private OUT.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/../noisemap24-intent-scorer:$PWD/../noisemap23-scorer:${PYTHONPATH:-}"
stage="${1:?check|union|components|fit|inner|pool|generate|score|compare}"
shift
if [[ "$stage" == check ]]; then
    (cd ../noisemap24-intent-results && python -IB verify.py)
    python -IB evidence.py --check
    python -B -m unittest -v test_decision test_components test_union25
    exit 0
fi
: "${OLD:?23 archive}" "${R24:?24 archive}" "${P1:?design}" "${OUT:?private 25 run}"
export OLD R24 P1 OUT
python -IB - <<'PY'
from pathlib import Path
import os
out = Path(os.environ["OUT"])
if not out.is_absolute():
    raise ValueError("absolute OUT required")
out = out.resolve()
for parent in [Path.cwd().parents[2], *(Path(os.environ[k]).resolve() for k in ("P1","OLD","R24"))]:
    if out==parent or parent in out.parents or out in parent.parents:
        raise ValueError("use a separate private directory")
PY
mkdir -p "$OUT"
if [[ "$stage" == union ]]; then
    python -Bu union25.py --output "$OUT/union.json"
    exit 0
fi
: "${NAV8:?tokens}" "${FEATURE_LOCAL:?features}"
export NAV8 FEATURE_LOCAL
if [[ "$stage" == components ]]; then
    : "${Z:?old archive}"
    export Z
    python -Bu components.py --output "$OUT/components.json" "$@"
    exit 0
fi
: "${NEW:?fc35ede archive}"
export NEW
if [[ "$stage" == inner ]]; then
    python -Bu inner25.py "$@"
    exit 0
fi
arm="${1:?arm}"
seed="${2:?seed}"
shift 2
[[ "$arm" =~ ^(both|utility|direct|blind)$ && "$seed" =~ ^(19|37|71)$ ]] || exit 2
run="$OUT/J${seed}_$arm"
if [[ "$stage" == fit ]]; then
    [[ $# == 0 || ( $# == 1 && "$1" == --resume ) ]] || exit 2
    python -Bu judge25.py fit "$run" --arm "$arm" --seed "$seed" --workers 4 "$@"
    exit 0
fi
: "${Z:?old archive}"
export Z
env_live() {
    : "${G:?repository}" "${QROOT:?high root}" "${NAV8:?tokens}" "${FEATURE_LOCAL:?feature cache}" "${HIGH:?old high}" "${IL_CKPT:?IL}" "${BANK_ROOT:?bank}" "${METRIC_ROOT:?metrics}"
    export G QROOT NAV8 FEATURE_LOCAL HIGH IL_CKPT BANK_ROOT METRIC_ROOT
    export P="$(dirname "$PWD")" ST="$(dirname "$PWD")/noisemap20-stage1"
    export S="$P/noisemap19-intent-sft"
    d="$P/noisemap20-stage2"
    c="$P/noisemap20-value-results/code"
    export PYTHONPATH="$c:$d/attribution/code:$P/noisemap20-intent-attribution:$d/matched-value/code:$d/value/code:$d/p1-transfer/code:$d/p1-value/code:$P/noisemap20-intent-value:$d/p2-allocation/code:$P/noisemap19-sft-results/code:$S:$G:$P/noisemap20-value-exploration:${PYTHONPATH:-}"
    : "${NEW:?original fc35ede archive}"
    export NEW
}
case "$stage" in
    generate|score) env_live ;;
    compare|pool) ;;
    *) exit 2 ;;
esac
if [[ "$stage" == score ]]; then export CUDA_VISIBLE_DEVICES=''; fi
python -Bu judge25.py "$stage" "$run" "$@"
