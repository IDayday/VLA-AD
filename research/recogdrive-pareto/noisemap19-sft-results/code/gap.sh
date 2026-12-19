set -euo pipefail
export PYTHONPATH="$R/code:$G:$PYTHONPATH"
mkdir -p "$1"
pids=()
for rank in $(seq 0 15);do
 CUDA_VISIBLE_DEVICES=$rank python -Bu "$R/code/predict_gap.py" "$rank" "$@" >"$1/g$rank.log" 2>&1 &
 pids+=($!)
done
for p in "${pids[@]}";do wait "$p" || rc=1;done
exit "${rc:-0}"
