#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export PYTHONDONTWRITEBYTECODE=1
exec /usr/local/bin/python3 -u -B code/netcheck.py "$1"
