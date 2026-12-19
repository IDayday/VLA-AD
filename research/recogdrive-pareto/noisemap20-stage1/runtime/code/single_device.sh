#!/usr/bin/env bash
# Serialize auxiliary, single-process work per physical device on a shared SFT node.
set -euo pipefail
: "${FEATURE_LOCAL:?node-local directory}"
card=$1
shift
[[ "$card" =~ ^([0-9]|1[0-5])$ ]] || exit 64
if [[ -s "$FEATURE_LOCAL/aux-reserve-$card.pid" ]]; then
    read -r owner < "$FEATURE_LOCAL/aux-reserve-$card.pid"
    if [[ "$owner" =~ ^[0-9]+$ ]] && [[ -r /proc/$owner/cmdline ]] && grep -aq 'train_joint.py' "/proc/$owner/cmdline"; then
        card=$(((card + 1) % 16))
    fi
fi
exec 9>>"$FEATURE_LOCAL/aux-$card.lock"
flock -x 9
export CUDA_VISIBLE_DEVICES=$card
exec "$@"
