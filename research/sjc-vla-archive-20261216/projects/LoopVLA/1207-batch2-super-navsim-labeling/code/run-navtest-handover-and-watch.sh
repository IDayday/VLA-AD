#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"
handover="$SUPER_TASK/work/navtest-s20261121/dlc-handover"
phase=handover
trap 'status=$?; printf "phase=%s status=%s\n" "$phase" "$status" > "$handover/supervisor-exit.txt.tmp"; mv "$handover/supervisor-exit.txt.tmp" "$handover/supervisor-exit.txt"' EXIT
rm -f "$handover/supervisor-exit.txt"
"$SUPER_PY" -B -u "$SUPER_TASK/code/scheduled_navtest_handover.py" --at "$1"
phase=public_monitor
"$SUPER_PY" -B -u "$SUPER_TASK/code/watch-dlc-navtest.py"
