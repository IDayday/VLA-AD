#!/usr/bin/env bash
# Serialize single-process auxiliary jobs. A long run can reserve an even device.
# Short jobs on the same device then share the neighbouring lock, in sequence.
set -euo pipefail
: "${FEATURE_LOCAL:?node-local directory}"
card=$1
shift
[[ "$card" =~ ^([0-9]|1[0-5])$ ]] || exit 64
reserve=0
if [[ "${1:-}" == "--reserve" ]]; then
    shift
    (( card % 2 == 0 )) || exit 64
    reserve=1
fi
owner_file="$FEATURE_LOCAL/aux-reserve-$card.pid"
if (( ! reserve )) && [[ -s "$owner_file" ]]; then
    owner=""
    read -r owner < "$owner_file" || :
    if [[ "$owner" =~ ^[0-9]+$ ]] && [[ -r /proc/$owner/cmdline ]] && grep -aqE 'train_(joint|pairs|g)\.py' "/proc/$owner/cmdline"; then
        card=$(((card+1)%16))
    fi
fi
exec 9>>"$FEATURE_LOCAL/aux-$card.lock"
flock -x 9
if (( reserve )); then
    printf '%s\n' "$$" > "$owner_file.$$"
    mv "$owner_file.$$" "$owner_file"
fi
export CUDA_VISIBLE_DEVICES=$card
exec "$@"
