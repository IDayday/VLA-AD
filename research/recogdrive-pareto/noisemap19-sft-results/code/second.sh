#!/bin/bash
# Hand over the four local 8-device slots, overriding the original single-lane queue.
# Job assignments are disjoint across nodes. Locks are LOCAL to a node here.
set -euo pipefail
umask 077
lane=$1
slot=$2
first=$3
next=$4
legacy=${5:-}
case $lane in
 base) lock=sft; queue=queue;;
 extra) lock=sft-extra; queue=extraqueue;;
 *) exit 64;;
esac
if [[ -n $legacy ]];then
  # The former next job is already active on the OTHER node.
  test -s "$P1/formal/$legacy/config.json"
  exec 6>>"$P1/formal/$legacy/active.lock"
  flock -n 6
fi
echo "$(date -u) handover armed $lane $slot $first -> $next"
exec 5>>"$FEATURE_LOCAL/$lock-$slot.lock"
flock 5
test "$(cat "$P1/formal/$first/complete")" = 133000
if [[ -n $legacy ]];then flock -u 6;fi
flock -u 5
echo "$(date -u) slot released $lane $slot $next"
exec bash "$R/code/$queue.sh" "$slot" "$next"
