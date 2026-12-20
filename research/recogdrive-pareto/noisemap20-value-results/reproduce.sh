#!/usr/bin/env bash
# Serial reference. Use the stage-2 environment and a fresh private output directory.
set -euo pipefail
umask 077
: "${NEW:?}" "${P1:?}" "${G:?}" "${NAV8:?}" "${FEATURE_LOCAL:?}" "${HIGH:?}" "${QROOT:?}" "${IL_CKPT:?}" "${BANK_ROOT:?}" "${METRIC_ROOT:?}"
export NEW P1 G NAV8 FEATURE_LOCAL HIGH QROOT IL_CKPT BANK_ROOT METRIC_ROOT
here="$(cd "$(dirname "$0")" && pwd)"
export P="$(dirname "$here")" ST="$(dirname "$here")/noisemap20-stage1"
export S="$P/noisemap19-intent-sft"
t="$P/noisemap20-value-exploration"
d="$P/noisemap20-stage2"
at="$d/attribution/code"
v="$d/value/code"
c="$here/code"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$c:$at:$P/noisemap20-intent-attribution:$d/matched-value/code:$v:$d/p1-transfer/code:$d/p1-value/code:$P/noisemap20-intent-value:$d/p2-allocation/code:$P/noisemap19-sft-results/code:$S:$G:$t:${PYTHONPATH:-}"
unset PYTHONOPTIMIZE
cpu(){ CUDA_VISIBLE_DEVICES='' python -Bu "$@"; }
shards(){ local n=$1; shift; for ((r=0;r<n;r++)); do python -Bu "$@" "$r" "$n"; done; }
case "${1:-}" in
audit)
    mkdir -p "$NEW"
    (cd "$t" && python -IB recompute.py --check && python -B -m unittest -v test_tools)
    cpu "$t/cache_checks.py" "$P1/attribution/e50" "$NEW/audit" --high "$HIGH"
    cpu "$c/audit_extra.py"
    cpu "$P/noisemap20-intent-delivery/prepare_slots.py" "$P1" "$NAV8" "$HIGH/../v1.npy" "$NEW/slots"
    cpu "$c/branches.py" ;;
refit)
    x="$NEW/ref"; a="$P1/attribution/e50"
    mkdir -p "$x/g19/refit"
    for f in "$a"/*; do [[ $(basename "$f") == g19 ]] || ln -s "$f" "$x/";done
    for f in "$a/g19"/*;do [[ $(basename "$f") == refit ]] || ln -s "$f" "$x/g19/";done
    for arm in G0 G2; do
        cp -a "$a/g19/refit/$arm" "$x/g19/refit/"
        for r in {0..7}; do python -Bu "$at/refit_g.py" "$x" "$arm" direct --rank "$r" --world 8; done
    done
    cpu "$at/refit_score.py" "$x" "$NEW/score" G0 G2 --world 8 --workers 14 ;;
teacher)
    python -Bu "$v/extract.py" "$NEW/probe" full 200 0 1 --test
    cpu "$v/label.py" "$NEW/probe" --test --ranks 1 --workers 4
    for tag in full neg high; do
        if [[ $tag == neg ]];then shards 16 "$c/table.py" teacher_neg
        else shards 16 "$v/extract.py" "$NEW/$tag" "$tag" 200; fi
        cpu "$v/label.py" "$NEW/$tag" --workers 22
        cpu "$v/fit_value.py" "$NEW/$tag"
    done
    cpu "$t/switch_value.py" "$NEW/full/labels.npz" "$NEW/full" "$NEW/targets.private.npz"
    cpu "$at/fit_heads.py" "$NEW/full" "$NEW/heads" "$QROOT/matched/200/verified.json" ;;
lock)
    for mode in V1 V2 V3 shift; do
        for seed in 19 37 71; do cpu "$c/learn.py" "$mode" "$seed";done
    done
    for fold in 0 1 2;do for seed in 19 37 71;do cpu "$c/learn.py" V3 "$seed" "$fold";done;done
    cpu "$c/lock.py" --oof ;;
direct)
    for names in A,B,IL D0 neg,High;do
        n=16
        if [[ $names == D0 ]];then n=8;fi
        shards "$n" "$c/deploy.py" "$names"
        cpu "$c/deploy.py" score "$names"
    done
    cpu "$c/results.py" D0 A B IL neg High ;;
pool)
    for tag in D0 neg High;do
        shards 16 "$c/table.py" "$tag"
        cpu "$c/table.py" score "$tag" 16
    done
    shards 16 "$c/extra.py"
    cpu "$c/extra.py" score ;;
analysis)
    for tag in D0 neg High;do cpu "$c/discovery.py" "$tag";done
    for script in coverage external compare robustness;do cpu "$c/$script.py";done ;;
branch)
    python -Bu "$c/train_pairs.py" "${2:?repair, refresh or matched}" ;;
*) echo 'audit | refit | teacher | lock | direct | pool | analysis | branch ARM';exit 2 ;;
esac
