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
