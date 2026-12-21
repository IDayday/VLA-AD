set -eu
if [[ $1 == P ]];then
 until [[ -s "$X/fresh$2.status" ]];do sleep 5;done
 test "$(cat "$X/fresh$2.status")" = 0
fi
shift 2
bash "$X/live.sh" score "$@" &
p=$!
bash "$X/live.sh" generate "$@"
wait "$p"
