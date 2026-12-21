set -euo pipefail
for slot in a b;do
 until [[ -s "$X/fresh$slot.status" ]];do sleep 5;done
 test "$(cat "$X/fresh$slot.status")" = 0
done
date -u
bash run.sh fresh score --limit 16384 --world 4 --rank "$1" --workers 30
