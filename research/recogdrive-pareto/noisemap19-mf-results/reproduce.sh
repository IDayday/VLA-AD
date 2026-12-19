#!/usr/bin/env bash
# Use separate, dependency-compatible interpreters if needed in other installations.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
export V=$(realpath "$here/../noisemap19-intent-v2")
: "${WORK:?}" "${MF:?}" "${DATASET:?}" "${PILOT82:?}" "${METRIC_ROOT:?}" "${V1_WORK:?}" "${LAST:?}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset LIMIT PYTHONOPTIMIZE
mkdir -p "$WORK"
cd "$V"
python -B retry_oof.py --work "$V1_WORK" > "$WORK/paired-retry-oof.json"
bash p2_pipeline.sh archive cal
for f in cal train eval;do
    bash p2_pipeline.sh tokens "$f"
    python -B "$here/shard.py" "$f" 16
    python -B "$here/pool.py" export "$f"
    python -B "$here/pool.py" score "$f"
    if [[ "$f" != train ]];then bash p2_pipeline.sh analyze "$f";fi
    if [[ "$f" = train ]];then bash p2_pipeline.sh router cal;fi
done
bash p2_pipeline.sh router eval
python -B "$here/aggregate.py" > "$WORK/deployment.json"
