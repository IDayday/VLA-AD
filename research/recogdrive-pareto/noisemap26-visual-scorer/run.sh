#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/../noisemap25-decision-audit:$PWD/../noisemap24-intent-scorer:$PWD/../noisemap23-scorer:${PYTHONPATH:-}"
stage="${1:?check|audit|manifest|pack|fit|compare|panel}"
shift
if [[ "$stage" == check ]]; then
    (cd ../noisemap25-decision-results && python -IB verify.py)
    python -IB evidence26.py --check
    python -B -m unittest -v test_pack26 test_metrics26 test_scorer26
    exit 0
fi
: "${OUT:?new private directory}"
export OUT
python -IB - <<'PY'
from pathlib import Path
import os
dest = Path(os.environ["OUT"])
if not dest.is_absolute():
    raise ValueError("absolute OUT required")
out = dest.resolve()
roots = [Path.cwd().parents[2]] + [Path(os.environ[k]).resolve() for k in
        ("OLD","Z","NEW","P1","FEATURE_LOCAL","NAV8") if os.environ.get(k)]
for parent in roots:
    if out==parent or parent in out.parents or out in parent.parents:
        raise ValueError("use a separate, private OUT")
dest.mkdir(parents=True,exist_ok=True)
PY
if [[ "$stage" == pack ]]; then
    tier="${1:?pilot|dense|dev}"
    shift
    case "$tier" in
      pilot|dense) m="$OUT/$tier/manifest.npz"; v="$OUT/$tier/vision" ;;
      dev) m="$OUT/dev.npz"; v="$OUT/dev-vision" ;;
      *) exit 2 ;;
    esac
    python -Bu pack26.py "$@" --out "$v" --manifest "$m"
    exit 0
fi
: "${P1:?design}" "${OLD:?23 archive}" "${NAV8:?token index}" "${FEATURE_LOCAL:?complete VLM cache}"
export P1 OLD NAV8 FEATURE_LOCAL
case "$stage" in
    panel)
        : "${Z:?2cf6a9b archive}"
        export Z
        python -Bu panel26.py "$@" ;;
    manifest|audit|fit|compare)
        : "${NEW:?fc35ede archive}"
        export NEW
        python -Bu fit26.py "$stage" "$@" ;;
    *) exit 2 ;;
esac
