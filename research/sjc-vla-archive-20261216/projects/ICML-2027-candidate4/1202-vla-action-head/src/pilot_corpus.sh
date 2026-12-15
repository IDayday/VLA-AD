#!/usr/bin/env bash
set -euo pipefail
python3 -B src/corpus.py --split TRAIN --partial --limit 12288 --output runtime/corpus-pilot
python3 -B src/corpus.py --split TUNE --partial --limit 2048 --output runtime/corpus-pilot
