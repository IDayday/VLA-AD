#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${ZERO_NAVSAFE_EVAL_PYTHON:-python}
if [[ ${1:-} == -m && ${2:-} == navsafe.cli.eval_entry ]]; then
    shift 2
    exec "$python_bin" -B "$here/zero_navsafe_adapter.py" "$@"
fi
exec "$python_bin" -B "$@"
