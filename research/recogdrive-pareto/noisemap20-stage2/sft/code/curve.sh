set -euo pipefail
export PYTHONPATH="$R/code:$G:$PYTHONPATH"
d=$1
shift
mkdir -p "$d"
pids=()
for rank in $(seq 0 15);do
 bash "$R/code/single_device.sh" "$rank" python -Bu "$R/code/curve.py" "$rank" 16 "$d" "$@" >"$d/gen-${1%%:*}-$rank.log" 2>&1 &
 pids+=($!)
done
for p in "${pids[@]}";do wait "$p" || rc=1;done
exit "${rc:-0}"
