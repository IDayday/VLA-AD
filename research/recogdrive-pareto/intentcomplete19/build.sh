#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
: "${DRIVESTA_ROOT:?Set DRIVESTA_ROOT}"
if [[ -f private/navtrain8_v1/READY.json ]]; then
  bash run.sh validate_bank.py
else
  for stage in census candidates map_labels select_rows refine audit_score assemble validate_bank; do
    bash run.sh "${stage}.py"
  done
fi
bash run.sh verify.py
bash run.sh quality.py
