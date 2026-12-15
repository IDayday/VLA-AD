#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"
run="$SUPER_TASK/work/navtest-s20261121"
mkdir -p "$run"
exec 9>"$run/runner.lock"
flock -n 9
printf '%s\n' "$$" > "$run/runner.pid"
script="$SUPER_TASK/code/full_navtest.py"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
"$SUPER_PY" -u "$script" prepare
if [[ -f "$run/ACCEPTED.json" ]]; then
    exit 0
fi
rm -f "$run/inference-exit.json"
for version in 1 2; do
    "$SUPER_PY" -u "$script" score --version "$version" >> "$run/score-v$version.log" 2>&1 &
    if [[ "$version" == 1 ]]; then
        v1_pid=$!
    else
        v2_pid=$!
    fi
done
infer_exit=0
"$SUPER_PY" -u "$script" predict >> "$run/predict.log" 2>&1 || infer_exit=$?
printf '{"exit_code":%s}\n' "$infer_exit" > "$run/inference-exit.tmp"
mv "$run/inference-exit.tmp" "$run/inference-exit.json"
v1_exit=0
v2_exit=0
wait "$v1_pid" || v1_exit=$?
wait "$v2_pid" || v2_exit=$?
if [[ "$infer_exit" != 0 || "$v1_exit" != 0 || "$v2_exit" != 0 ]]; then
    printf 'Stage exits: inference=%s v1=%s v2=%s\n' "$infer_exit" "$v1_exit" "$v2_exit" >&2
    exit 2
fi
"$SUPER_PY" -u "$script" finish
