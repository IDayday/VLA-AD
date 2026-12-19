#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${DRIVESTA_ROOT:?Set the DriveSTA archive directory}"
: "${INTENT_CACHE:?Set an empty private scratch directory for this build}"
mkdir -p "$INTENT_CACHE"
if [[ -n $(find "$INTENT_CACHE" -maxdepth 1 -type f -print -quit) ]];then
 echo 'Use an empty scratch directory for a fresh build. Resume individual stages with run.sh.' >&2
 exit 1
fi
bash run.sh replay_round.py
for layer in grid full archive v1 interaction behavior sta;do
    bash run.sh read_layer.py "$layer" "${NWORK:-6}"
done
for step in count_exact intent_audit check_labels sensitivity matched verify;do
    bash run.sh "$step.py"
done
