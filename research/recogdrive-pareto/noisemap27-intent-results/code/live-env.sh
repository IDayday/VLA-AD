set -eo pipefail
export ST="$P/noisemap20-stage1" S="$P/noisemap19-intent-sft"
d="$P/noisemap20-stage2"
c="$P/noisemap20-value-results/code"
export PYTHONPATH="$J:$P/noisemap26-visual-scorer:$P/noisemap25-decision-audit:$P/noisemap24-intent-scorer:$P/noisemap23-scorer:$P/noisemap21-direct-value:$c:$d/attribution/code:$P/noisemap20-intent-attribution:$d/matched-value/code:$d/value/code:$d/p1-transfer/code:$d/p1-value/code:$P/noisemap20-intent-value:$d/p2-allocation/code:$P/noisemap19-sft-results/code:$S:$G:$P/noisemap20-value-exploration:$PYTHONPATH"
