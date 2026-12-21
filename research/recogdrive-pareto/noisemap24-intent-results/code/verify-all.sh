set -euo pipefail
for i in {0..3};do
 until [[ -s "$X/score$i.status" ]];do sleep 6;done
 test "$(cat "$X/score$i.status")" = 0
done
bash run.sh fresh verify --limit 16384 > "$X/verified-16384.json"
