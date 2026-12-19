#!/usr/bin/env bash
# Separate single processes, one visible device per run, no model or sampler shared.
set -eu
: "${WORK:?}"
arms=(c2 gt multi intent prior joint balanced)
mode=$1
shift
cards=0
pids=()
for trial in "$@"; do
    seed=${trial%.*}
    key=${trial#*.}
    base=$WORK/shards/$mode-$trial
    mkdir -p "$base"
    for arm in "${arms[@]}"; do
        test "$cards" -lt 16
        out=$base/$arm
        if [[ -e "$out/$arm/summary.json" ]]; then continue; fi
        test ! -e "$out"
        (
            export CUDA_VISIBLE_DEVICES=$cards RUN_ROOT=$out
            date -u
            bash launch.sh --mode "$mode" --seed "$seed" --eval-key "$key" --arms "$arm" --budgets
            date -u
        ) >"$out.log" 2>&1 &
        pids+=("$!")
        cards=$((cards+1))
    done
done
if [[ "$mode" == repeat && "${P2_BASE:-}" != "" ]]; then
    export PYTHONPATH="$PWD:$PYTHONPATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    export PYTHONHASHSEED=0 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 NUPLAN_MAP_VERSION=nuplan-maps-v1.0
    export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PG_MICROBATCH=2 SLOT=B
    for n in 0 1;do
        i=$((P2_BASE+n))
        export RUN_ROOT=$WORK/candidate-$i CUDA_VISIBLE_DEVICES=$((n+14))
        if [[ -s "$RUN_ROOT/run.json" ]];then continue;fi
        test ! -e "$RUN_ROOT"
        python -Bu ../noisemap19-intent-learning-results/src/candidate.py "$i" >"$RUN_ROOT.log" 2>&1 &
        pids+=("$!")
    done
fi
result=0
for pid in "${pids[@]}";do wait "$pid" || result=1; done
exit "$result"
