#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
stage="${1:-}"
if [[ "$stage" == check ]]; then
    (cd ../noisemap21-direct-results && python -IB verify.py)
    python -IB edge.py --check
    python -B -m unittest -v test_bank test_quality test_expand test_scorer
    exit 0
fi
: "${P1:?design root}" "${OUT:?new private root}" "${NAV8:?nav8}"
for d in "$P1" "$OUT" "$NAV8"; do [[ "$d" = /* ]] || exit 2; done
mkdir -p "$OUT"
export P1 OUT NAV8
shift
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
if [[ "$stage" == bank ]]; then
    python -Bu bank.py "$NAV8" "$P1" "${HIGH:?old High path}" "$OUT/bank.json" "$@"
    exit 0
fi
: "${NEW:?fc35ede archive}" "${FEATURE_LOCAL:?VLM cache}"
export NEW FEATURE_LOCAL
if [[ "$stage" == expand ]]; then
    action="${1:?plan/generate/score/verify}"
    shift
    if [[ "$action" == generate || "$action" == score ]]; then env_live; fi
    if [[ "$action" == score ]]; then export CUDA_VISIBLE_DEVICES=''; fi
    python -Bu expand.py "$action" "$OUT/extra" "$NEW" "$P1" "$@"
    exit 0
fi
tag="${1:?unique model tag}"
[[ "$tag" =~ ^[A-Za-z][A-Za-z0-9_-]*$ ]] || exit 2
shift
run="$OUT/$tag"
case "$stage" in
    fit)
        export HIGH
        workers="${NPROC:-1}"
        [[ "$workers" =~ ^[1-9][0-9]*$ ]] || exit 2
        if (( workers > 1 )); then
            python -Bu -m torch.distributed.run --standalone --nproc_per_node "$workers" learn23.py "$run" "$@"
        else
            python -Bu learn23.py "$run" "$@"
        fi ;;
    cache|pool)
        : "${Z:?2cf6a9b private parent}"
        export Z
        if [[ "$stage" == cache ]]; then
            python -Bu cached23.py "$run" "$@"
        else
            python -Bu eval23.py pool "$run" --folder "$OUT/recovery/rebuilt" "$@"
        fi ;;
    generate|score|compare)
        k="${1:?1 or 16}"
        shift
        [[ "$k" =~ ^(1|16)$ ]] || exit 2
        if [[ "$stage" == compare ]]; then
            : "${Z:?2cf6a9b private parent}"
            export Z
        else
            env_live
        fi
        if [[ "$stage" == score ]]; then export CUDA_VISIBLE_DEVICES=''; fi
        python -Bu eval23.py "$stage" "$run" --k "$k" "$@" ;;
    *) echo 'bash run.sh check|bank|fit|cache|pool|expand|generate|score|compare' >&2; exit 2 ;;
esac
