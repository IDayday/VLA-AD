#!/usr/bin/env bash
# Run "export" only in the upstream environment. All other stages use VLA-AD.
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
: "${WORK:?Set WORK to a new private absolute directory}"
[[ $WORK = /* ]] || { echo 'Need absolute WORK' >&2; exit 2; }
mkdir -p "$WORK"
task=${1:?Choose tokens, export, score, archive, analyze or router}
fold=${2:-cal}
case "$fold" in cal|train|eval) ;; *) exit 2;; esac
stem=$WORK/$fold
limit=()
if [[ -n "${LIMIT:-}" ]]; then limit=(--limit "$LIMIT"); fi
keys=(239 91 137)
# The training bank is used solely by the router experiment.
if [[ $fold == train ]]; then keys=(91); fi
analyze() {
    python -B p2_schedule.py --reference "$1-239.npz" --first "$1-91.npz" \
        --second "$1-137.npz" --out "$1-search.json"
}
case "$task" in
  tokens)
    python -B p2_bank.py tokens --fold "$fold" "${limit[@]}" --out "$stem.txt"
    ;;
  export)
    : "${MF:?Set MF to verified pinned checkout}" "${OPENSCENE_DATA_ROOT:?}"
    for k in "${keys[@]}"; do
        python -B mf_export.py --repo "$MF" --tokens "$stem.txt" \
            --out "$stem-mf-$k" --seed "$k" --repeats 16
    done
    ;;
  score)
    : "${METRIC_ROOT:?}" "${PILOT82:?}"
    for k in "${keys[@]}"; do
        python -B p2_bank.py score --fold "$fold" "${limit[@]}" --export "$stem-mf-$k" \
            --seed "$k" --out "$stem-$k.npz"
    done
    ;;
  archive)
    [[ $fold != train ]] || exit 2
    for k in "${keys[@]}"; do
        python -B p2_bank.py archive --fold "$fold" "${limit[@]}" --seed "$k" \
            --out "$stem-archive-$k.npz"
    done
    analyze "$stem-archive"
    ;;
  analyze)
    [[ $fold != train ]] || exit 2
    analyze "$stem"
    ;;
  router)
    [[ $fold != train ]] || exit 2
    python -B router_lab.py --train "$WORK/train-91.npz" --test "$stem-137.npz" \
        --out "$stem-router.json"
    ;;
  *) echo "Unknown task $task" >&2; exit 2;;
esac
