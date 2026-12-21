#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
P="$(dirname "$PWD")"
export PYTHONPATH="$P/noisemap26-visual-scorer:$P/noisemap25-decision-audit:$P/noisemap24-intent-scorer:$P/noisemap23-scorer:${PYTHONPATH:-}"
stage="${1:?check|teacher|targets|fit|inner|panel|execution}"
shift
if [[ "$stage" == check ]]; then
    python -IB ../noisemap26-visual-results/verify.py
    python -IB evidence27.py --check
    python -B -m unittest -v test_teacher27 test_policy27 test_targets27 test_execution27
    exit 0
fi
: "${OUT:?new private directory}" "${P1:?design}" "${NEW:?D0 pool}" "${OLD:?Dense4096 root}" "${NAV8:?token index}" "${FEATURE_LOCAL:?complete feature cache}"
export P1 NEW OLD NAV8 FEATURE_LOCAL OUT
python -IB - <<'PY'
from pathlib import Path
import os
roots = [Path.cwd().parents[2]]
for name in ("P1","NEW","OLD","NAV8","FEATURE_LOCAL","QROOT","R26"):
    if os.environ.get(name):
        root = Path(os.environ[name])
        if not root.is_absolute():
            raise ValueError("absolute path required for "+name)
        roots.append(root.resolve())
dest = Path(os.environ["OUT"])
if not dest.is_absolute():
    raise ValueError("absolute OUT required")
d = dest.resolve()
if any(d == r or r in d.parents or d in r.parents for r in roots):
    raise ValueError("use separate private OUT")
d.mkdir(parents=True,exist_ok=True)
PY
case "$stage" in
  teacher) python -Bu teacher27.py --output "$OUT/teacher27.json" ;;
  targets) python -Bu targets27.py --out "$OUT/targets" ;;
  fit|inner|panel) python -Bu policy27.py "$stage" "$@" ;;
  execution)
    : "${G:?repository}" "${QROOT:?matched D0 archive}"
    export G QROOT
    export PYTHONPATH="$PYTHONPATH:$P/noisemap20-stage2/value/code:$P/noisemap20-stage2/sft/code:$G"
    python -Bu fit_execution27.py "$@"
    ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
