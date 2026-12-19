#!/usr/bin/env bash
# Set P1, FEATURE_LOCAL, RUNNER and the SFT environment before launching.
set -euo pipefail
umask 077
slot=$1
shift
case "$slot" in
  0) devices=0,1,2,3,4,5,6,7;port=29771;;
  1) devices=8,9,10,11,12,13,14,15;port=29772;;
  *) exit 64;;
esac
mkdir -p "$P1/formal"
exec 7>"$FEATURE_LOCAL/sft-extra-$slot.lock"
flock -n 7
echo "Slot $slot pending dataset check $(date -u)"
until test -s "$FEATURE_LOCAL/complete" && test -s "$P1/design/exposure.json";do sleep 5;done
for run in "$@";do
 arm=${run%-*}
 seed=${run#*-}
 task=$P1/formal/$run
 mkdir -p "$task"
 exec 8>"$task/active.lock"
 flock -n 8 || exit 9
 if [[ -s "$task/complete" ]];then continue;fi
 export NCCL_DEBUG=WARN
 options=()
 if [[ -s "$task/config.json" ]];then
   test -s "$task/checkpoints/last.ckpt"
   options=(--resume "$task/checkpoints/last.ckpt")
 fi
 echo "Starting $run $(date -u)"
 bash "$RUNNER" "$devices" "$port" "$arm" "$task" --seed "$seed" --scale .2 "${options[@]}" >>"$task/runner.log" 2>&1
 test "$(cat "$task/complete")" = 133000
 echo "Completed $run $(date -u)"
done
