#!/usr/bin/env bash
# For a trusted server with the private inputs and 16 devices.
set -eo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
export P="$G/research/recogdrive-pareto"
export J="$P/noisemap27-intent-policy"
cd "$J"
stage=${1:?check, train, adapter, audit, single, profile or score}
wait_all() {
  rc=0
  for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
  test "$rc" = 0
  pids=()
}
case "$stage" in
check)
  bash run.sh check
  CUDA_VISIBLE_DEVICES=0 bash run.sh teacher
  bash run.sh targets
  ;;
train)
  for spec in 0:value 5:winner 10:regret; do
    CUDA_VISIBLE_DEVICES="${spec%:*}" bash run.sh fit --arm "${spec#*:}" --workers 4 &
    pids+=($!)
  done
  wait_all
  CUDA_VISIBLE_DEVICES=0 bash run.sh inner --workers 4
  python -B "$here/lock.py"
  CUDA_VISIBLE_DEVICES=0 bash run.sh panel --workers 4
  ;;
adapter)
  (source "$here/live-env.sh"; CUDA_VISIBLE_DEVICES=0 python -B "$here/identity.py")
  for mode in smoke formal; do
    args=(--workers 2)
    if [[ "$mode" == smoke ]]; then args=(--smoke --workers 0); fi
    for spec in 0:good 8:control; do
      CUDA_VISIBLE_DEVICES="${spec%:*}" bash run.sh execution --arm "${spec#*:}" "${args[@]}" &
      pids+=($!)
    done
    wait_all
  done
  ;;
audit|single)
  source "$here/live-env.sh"
  parts=(forced extra)
  if [[ "$stage" == single ]]; then parts=(single); fi
  for part in "${parts[@]}"; do
    for rank in {0..15}; do
      CUDA_VISIBLE_DEVICES="$rank" python -B "$here/live27.py" "$part" "$rank" 16 &
      pids+=($!)
    done
    wait_all
  done
  ;;
profile)
  source "$here/live-env.sh"
  for spec in 0:parent 5:off 10:good; do
    CUDA_VISIBLE_DEVICES="${spec%:*}" python -B "$here/profile27.py" "${spec#*:}" &
    pids+=($!)
  done
  wait_all
  ;;
score)
  source "$here/live-env.sh"
  for part in forced extra single; do
    python -B "$here/score27.py" "$part" 32
    python -B "$here/report27.py" "$part"
  done
  ;;
*) exit 2 ;;
esac
