#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
bash code/phase5/run.sh smoke16 --first-epoch
bash code/phase5/run.sh smoke16 --resume 1
