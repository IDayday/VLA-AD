#!/usr/bin/env bash
set -eo pipefail
umask 077
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${1:?private R34 environment file}"
worker="${2:?unique R34 worker name}"
cd "$here"
exec python -Bu node34.py --worker "$worker"
