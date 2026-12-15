#!/usr/bin/env bash
set -euo pipefail
pilot=$(cd -- "$(dirname -- "$0")/.." && pwd)
shared=/mnt/workspace/dlc-gpu-report/devtools
local_cache="$pilot/env/report-browser"
mkdir -p "$local_cache/font-cache" "$pilot/tmp/report-browser"
sed "s|$shared/font-cache|$local_cache/font-cache|g" "$shared/fonts.conf" > "$local_cache/fonts.conf"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$shared/python"
export PLAYWRIGHT_BROWSERS_PATH="$shared/browsers"
export LD_LIBRARY_PATH="$local_cache/sysroot/usr/lib/x86_64-linux-gnu:$shared/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export FONTCONFIG_FILE="$local_cache/fonts.conf"
export TMPDIR="$pilot/tmp/report-browser" XDG_CACHE_HOME="$local_cache" XDG_CONFIG_HOME="$local_cache"
exec python3 -B "$pilot/src/motion_report_check.py"
