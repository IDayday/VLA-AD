set -euo pipefail
arm=$1
ck=$2
out=$3
mkdir -p "$out"
pids=()
for rank in $(seq 0 15);do
 if [[ ! -f "$out/scores-$rank.json" ]];then
 CUDA_VISIBLE_DEVICES=$rank python -Bu "$R/code/navtest.py" "$arm" "$ck" "$out" --rank "$rank" > "$out/$rank.log" 2>&1 &
 pids+=($!)
 fi
done
for p in "${pids[@]}";do wait "$p" || rc=1;done
exit "${rc:-0}"
