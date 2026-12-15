#!/usr/bin/env bash
set -euo pipefail
task=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$task"
scope="${1:?Expected engineering gate or full test}"
python3 -B src/world4scorer_public_mechanism.py --scope "$scope" --workers "${2:?Expected CPU workers}"
if [[ "$scope" == gate ]]; then
    python3 -B src/world4scorer_public_mechanism_queue.py full --replay "${3:-v1}"
fi
