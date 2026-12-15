#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 6 ]]; then
  echo 'Usage: score_clean_run.sh {v1,v2} {TRAIN,TUNE} 00 INPUT_DIR SCORE_DIR WORKERS' >&2
  exit 2
fi
protocol=$1
split=$2
shard=$3
input=$4
output=$5
workers=$6
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ ! -f "$input/complete.json" || ! "$shard" =~ ^[0-9]{2}$ ]]; then
  echo 'Expected a completed candidate menu plan and a two-digit shard ID' >&2
  exit 2
fi
score() {
  local name=$1 batch=$2 verify=$3
  local target="$output/$protocol/$name"
  if [[ ! -f "$target/complete.json" ]]; then
    python3 -B "$src/score_candidates.py" --protocol "$protocol" --split "$split" \
      --input "$input/$name.npz" --bank "$input/BANK.npz" --output "$target" \
      --workers "$workers" --batch-size "$batch" --verify-per-scene "$verify"
  fi
}
score "$split-$shard" 64 2
if [[ "$shard" == 00 ]]; then
  score "$split-controls" 2 4
fi
