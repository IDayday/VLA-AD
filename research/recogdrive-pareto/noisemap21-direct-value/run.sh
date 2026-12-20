#!/usr/bin/env bash
# Private outputs only. Leave the fc35ede caches unchanged.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
case "${1:-}" in
    check)
        (cd ../noisemap20-value-results && python -IB verify.py)
        (cd ../noisemap20-selector && python -IB recompute.py --check)
        python -B -m unittest -v test_direct test_live
        python -IB exploration_check.py
        python -IB allocation.py
        exit 0 ;;
esac
: "${NEW:?original fc35ede private root}" "${P1:?original full root}" "${OUT:?fresh output directory}"
export NEW P1 OUT
for d in "$NEW" "$P1" "$OUT"; do [[ "$d" = /* ]] || { echo "Use absolute paths" >&2; exit 2; }; done
mkdir -p "$OUT"
k="${2:-1}"
case "$k" in 1|8|16) ;; *) echo 'expected 1, 8 or 16'; exit 2 ;; esac
case "${1:-}" in
    fit)
        python -Bu optimize.py "$NEW" "$P1" "$OUT/models" ;;
    replay)
        python -Bu assess.py "$NEW" "$P1" "$OUT/models" "$OUT/cache.json" ;;
    live)
        : "${G:?repository}" "${QROOT:?high root}" "${NAV8:?tokens}" "${FEATURE_LOCAL:?feature cache}" "${HIGH:?old high}" "${IL_CKPT:?IL}" "${BANK_ROOT:?bank}" "${METRIC_ROOT:?metrics}"
        export G QROOT NAV8 FEATURE_LOCAL HIGH IL_CKPT BANK_ROOT METRIC_ROOT
        export P="$(dirname "$PWD")" ST="$(dirname "$PWD")/noisemap20-stage1"
        export S="$P/noisemap19-intent-sft"
        d="$P/noisemap20-stage2"
        c="$P/noisemap20-value-results/code"
        export PYTHONPATH="$c:$d/attribution/code:$P/noisemap20-intent-attribution:$d/matched-value/code:$d/value/code:$d/p1-transfer/code:$d/p1-value/code:$P/noisemap20-intent-value:$d/p2-allocation/code:$P/noisemap19-sft-results/code:$S:$G:$P/noisemap20-value-exploration:${PYTHONPATH:-}"
        for arm in direct mse rank; do
            dest="$OUT/live/$arm-$k"
            python -Bu live.py generate "$OUT/models/top1" "$arm" "$dest" --k "$k"
            CUDA_VISIBLE_DEVICES='' python -Bu live.py score "$dest" --workers "${CPU_WORKERS:-14}"
        done
        python -Bu assess.py "$NEW" "$P1" "$OUT/live" "$OUT/direct-$k.json" --live-k "$k" ;;
    *) echo "bash run.sh check|fit|replay|live [1|8|16]" >&2; exit 2 ;;
esac
