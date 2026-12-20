#!/usr/bin/env bash
# Run from a checkout of research/recogdrive-experiments. Private arrays never leave OUT.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
stage="${1:-}"
if [[ "$stage" == check ]]; then
    (cd ../noisemap21-direct-results && python -IB verify.py)
    python -IB evidence.py
    python -B -m unittest -v test_segments test_scene test_delivery test_rebuild
    exit 0
fi
: "${P1:?original design root}" "${OUT:?new private root}"
for d in "$P1" "$OUT"; do [[ "$d" = /* ]] || exit 2; done
mkdir -p "$OUT"
export P1 OUT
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
case "$stage" in
    previous)
        python -Bu delivery.py previous "${Z:?prior run}" "$P1" "$OUT/previous.json" ;;
    build|fit)
        python -Bu scene.py "$stage" "${NEW:?archive}" "$P1" "$OUT" "$@" ;;
    audit)
        python -Bu audit.py "${NEW:?archive}" "$P1" "${Z:?prior run}" "$OUT" "$@" ;;
    recover|rescore|report)
        case "$stage" in
            recover) env_live; action=generate ;;
            rescore) env_live; export CUDA_VISIBLE_DEVICES=''; action=score ;;
            report) action=report ;;
        esac
        python -Bu rebuild.py "$action" "${Z:?prior run}" "$P1" "$OUT/rebuilt" "$@" ;;
    generate|score|compare)
        arm="${1:?arm}"; k="${2:?1 or 16}"; shift 2
        [[ "$arm" =~ ^((global|token)_(mse|part|direct)|state_mse)$ && "$k" =~ ^(1|16)$ ]] || exit 2
        folder="$OUT/live/$arm-$k"
        case "$stage" in
            generate)
                env_live
                python -Bu delivery.py generate "$OUT/models" "$arm" "$k" "$folder" "$@" ;;
            score)
                env_live
                CUDA_VISIBLE_DEVICES='' python -Bu delivery.py score "$folder" "$@" ;;
            compare)
                python -Bu delivery.py compare "${Z:?prior run}" "$P1" "$folder" "$OUT/$arm-$k.json" "$@" ;;
        esac ;;
    *) echo 'bash run.sh check|previous|build|fit|audit|recover|rescore|report|generate|score|compare' >&2; exit 2 ;;
esac
