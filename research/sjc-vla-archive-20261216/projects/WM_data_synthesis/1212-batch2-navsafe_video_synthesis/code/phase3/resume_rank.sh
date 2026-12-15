#!/usr/bin/env bash
set -euo pipefail
source /usr/local/PPU_SDK/envsetup.sh ppu
exec bash code/run.sh phase3/resume_rank "$@"
