#!/usr/bin/env bash
# From a checkout of the same repository, using the completed fc35ede archive.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
here="$PWD"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONOPTIMIZE
if [[ "${1:-}" == "check" ]]; then
    (cd ../noisemap20-value-results && python -IB verify.py)
    python -IB recompute.py --check
    python -B -m unittest -v test_selector
    exit 0
fi
: "${NEW:?fc35ede private directory}" "${P1:?training root}" "${OUT:?new private output}"
export NEW P1 OUT
for path in "$NEW" "$P1" "$OUT"; do
    [[ "$path" = /* ]] || { echo "Use absolute paths" >&2; exit 2; }
done
mkdir -p "$OUT"
case "${1:-}" in
    fit)
        python -Bu ranker.py "$NEW" "$P1" "$OUT/models" ;;
    replay)
        python -Bu replay.py "$NEW" "$P1" "$OUT/models" "$OUT/selection.json" ;;
    fair)
        : "${G:?repository root}"
        export G P="$(dirname "$here")"
        d="$P/noisemap20-stage2"
        old="$P/noisemap20-value-results"
        export PYTHONPATH="$old/code:$d/attribution/code:$P/noisemap20-intent-attribution:$d/matched-value/code:$d/value/code:$d/p1-transfer/code:$d/p1-value/code:$P/noisemap20-intent-value:$d/p2-allocation/code:$P/noisemap19-sft-results/code:$P/noisemap19-intent-sft:$G:$P/noisemap20-value-exploration:${PYTHONPATH:-}"
        export CUDA_VISIBLE_DEVICES=''
        python -IB fair_value.py "$OUT/fair"
        for mode in V1-all V3-coherent; do
            for seed in 19 37 71; do
                python -Bu "$OUT/fair/learn_fair.py" "$mode" "$seed"
            done
        done
        python -Bu "$OUT/fair/lock_fair.py" ;;
    compare)
        python -Bu replay.py "$NEW" "$P1" "$OUT/models" "$OUT/selection_fair.json" --fair "$OUT/fair" ;;
    *) echo 'usage: bash run.sh {check|fit|replay|fair|compare}' >&2; exit 2 ;;
esac
