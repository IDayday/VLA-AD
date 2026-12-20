#!/usr/bin/env bash
# All raw outputs and weights stay outside the repository.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/../noisemap23-scorer:${PYTHONPATH:-}"
stage="${1:?check|routing|fresh|fit|pool|generate|score|compare}"
shift
if [[ "$stage" == check ]]; then
    (cd ../noisemap23-scorer-results && python -IB verify.py)
    python -IB evidence.py --check
    python -B -m unittest -v test_judge test_routing test_fresh
    exit 0
fi
: "${OUT:?new private directory}" "${P1:?design}" "${OLD:?23 run}"
for d in "$P1" "$OLD" "$OUT"; do [[ "$d" = /* ]] || exit 2; done
[[ "$OUT" != "$OLD" ]]
export OLD OUT P1
mkdir -p "$OUT"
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
if [[ "$stage" == fresh ]]; then
    action="${1:?plan|generate|score|verify}"
    shift
    if [[ "$action" == generate || "$action" == score ]]; then env_live; fi
    if [[ "$action" == score ]]; then export CUDA_VISIBLE_DEVICES=''; fi
    python -Bu fresh.py "$action" "$OUT/fresh" "${NEW:?archive}" "$P1" "$@"
    exit 0
fi
if [[ "$stage" == routing ]]; then
    python -Bu routing.py "$OUT/routing.json" "$@"
    exit 0
fi
tag="${1:?unique_run_name}"
[[ "$tag" =~ ^[A-Za-z][A-Za-z0-9_-]*$ ]] || exit 2
shift
case "$stage" in
    fit) python -Bu fit24.py "$OUT/$tag" "$@" ;;
    generate|score|pool|compare)
        if [[ "$stage" == generate || "$stage" == score ]]; then env_live; fi
        if [[ "$stage" == score ]]; then export CUDA_VISIBLE_DEVICES=''; fi
        python -Bu evaluate24.py "$stage" "$OUT/$tag" "$@" ;;
    *) echo 'unknown stage' >&2; exit 2 ;;
esac
