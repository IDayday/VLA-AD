#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export P="$(dirname "$PWD")" PYTHONPATH="${PYTHONPATH:-}"
stage="${1:?check|convert|fit|inner|panel|rerank|live|p1scores|plan|long|eval|curve}"
shift
if [[ "$stage" == check ]]; then
  (cd ../noisemap27-intent-results && python -IB verify.py)
  python -IB review_p1.py --check
  python -IB review_p2.py --check
  python -B -m unittest discover -v .
  exit 0
fi
: "${P1:?old design}" "${OUT:?new private output}"
export OUT P1
python -IB - <<'PY'
import os
from pathlib import Path
p = Path(os.environ["OUT"])
if not p.is_absolute():
    raise ValueError("absolute OUT required")
dest = p.resolve()
roots = [Path.cwd().parents[2]]+[Path(os.environ[k]).resolve() for k in
    ("P1","NEW","R26","R27","OLD","Z","QROOT","NAV8","BANK_ROOT","FEATURE_LOCAL") if os.environ.get(k)]
if any(dest==d or dest in d.parents or d in dest.parents for d in roots):
    raise ValueError("new private OUT outside original archives and repository required")
dest.mkdir(parents=True,exist_ok=True)
PY
case "$stage" in
 convert) exec python -Bu convert28.py --output "$OUT/convert28.json" ;;
 fit|inner|panel) exec python -Bu reliable28.py "$stage" "$@" ;;
 rerank) exec python -Bu rerank28.py "$@" ;;
 plan) exec python -Bu schedule28.py --p1 "$P1" "$@" ;;
 curve) exec python -Bu curves28.py "$@" ;;
esac
export G="${G:-$(cd "$P/../.." && pwd)}" J="$P/noisemap27-intent-policy"
export GCACHE="${GCACHE:-$OUT/unused-pilot-cache}"
source "$P/noisemap27-intent-results/code/live-env.sh"
case "$stage" in
 live) exec python -Bu live_p1.py "$@" ;;
 p1scores)
   base="$OUT/reliable28/live"
   for m in Dense4096 value repeat partition; do
     python -Bu eval28.py score --out "$base/$m" --workers "${WORKERS:-16}"
   done
   for m in Dense4096 value repeat partition; do
     python -Bu eval28.py report --out "$base/$m" --reference "$base/Dense4096" --reference "$base/value"
   done ;;
 long)
   GC="$P/noisemap20-stage2/grpo/code"
   export PYTHONPATH="$GC/pilot:$GC:$P/noisemap20-stage2/p2-learning/code:$P/noisemap20-mf-online/code:$P/noisemap19-intent-v2:$PYTHONPATH"
   exec torchrun --standalone --nnodes=1 --nproc_per_node="${GPUS:-1}" long28.py "$@" ;;
 eval) exec python -Bu eval28.py "$@" ;;
 *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
