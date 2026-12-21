set -euo pipefail
seed=$1
if [[ $seed == 19 ]];then key=D;else key=D$seed;fi
tags=("${key}_flat" "${key}_pair" "${key}_intent")
bash "$X/pool.sh" "$3" "${tags[@]}" >"$X/pool-$key.log" 2>&1 &
p=$!
bash "$X/series.sh" "$seed" "$2"
wait "$p"
