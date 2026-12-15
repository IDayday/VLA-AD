#!/usr/bin/env bash
set -eo pipefail

wm_task=$(cd "$(dirname "$0")/.." && pwd)
wm_team=/mnt/data/alpasim/0.197.0-ppu22
wm_stage=$1
shift
cd "$wm_task"
export ALPASIM_WORK_DIR="$wm_task/work/phase2-nurec"
if [[ "$wm_stage" == ga2 || "$wm_stage" == ga2-audit ]]; then
    export ALPASIM_WORK_DIR="$wm_task/work/phase3-ga2"
fi
if [[ "$wm_stage" == ga2 ]]; then
    wm_stage=run
    set -- --ga2-harmonizer "$@"
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
if [[ "$wm_stage" == run ]]; then
    source /usr/local/PPU_SDK/envsetup.sh ppu
fi
source "$wm_team/env.sh"
export LD_LIBRARY_PATH="$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
case "$wm_stage" in
    ga2-audit) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -B -u code/phase3/audit.py "$@" ;;
    run) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -B -u code/phase2_run.py "$@" ;;
    review) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -B -u code/phase2_review.py "$@" ;;
    *)
        printf 'Unknown phase 2 stage %s\n' "$wm_stage" >&2
        exit 2
        ;;
esac
