#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath "$here/../../runtime/edge-external/alpasim")
shard="$1"
[[ "$shard" =~ ^(0|[1-9]|1[0-5])$ ]]
printf -v label 'two-lane-shard-interleave-%02d-v3' "$shard"
if [[ "$shard" != 0 && -f "$root/two-lane-gate-v1/accepted.json" ]]; then
  exec "$here/alpa_16card_two_lane.sh" full "$label" --shard "$shard" --shards 16 --arms native-soft-mix winner
fi
exec "$here/alpa.sh" full "$root/$label" --shard "$shard" --shards 16 --arms native-soft-mix winner
