#!/usr/bin/env bash
# Run one real NavTest scene and fail on skipped or failed scoring.
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
source "$here/activate.sh"
set -u
umask 077
cd "$MF"
[[ $(git rev-parse HEAD) == 738ac91138bf033e0a7de312310fd1f1d946478b ]]
echo "0d780bdf95253e08ad2a0048bcdfe984108f048a60961f9c1cc21dca1844becc  $CHECKPOINT" | sha256sum -c -
mkdir -p "$here/logs"
log=$(mktemp "$here/logs/smoke.XXXXXXXX")
echo "Log $log"
DRY_RUN=0 AGENT_CONFIG=maneuverflow_agent INFERENCE_DEVICE="${INFERENCE_DEVICE:-cuda}" \
  MAX_SCENES=1 EXPERIMENT_NAME="smoke_tf_0906_$(basename "$log" | tr . _)" \
  bash scripts/evaluation/evaluate.sh 2>&1 | tee "$log"
grep -Fq 'Missing: 0, Unexpected: 0' "$log"
grep -Fq 'Number of successful scenarios: 1.' "$log"
grep -Fq 'Number of failed scenarios: 0.' "$log"
grep -Eq 'Final average score of valid results: [0-9]' "$log"
