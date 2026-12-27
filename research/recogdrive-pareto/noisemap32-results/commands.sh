#!/usr/bin/env bash
# Equivalent executed commands; private files supply existing input/output paths.
# Each node entry is launched as a detached subprocess with redirected private logs.
bash ../noisemap32-dial/node32.sh "$PRIVATE_ENV32"
# Node a: --arms BFD; node b: --arms AEC.
# The private environment exports R32_PROFILE pointing to the shared
# noisemap32-dial/execution-profile.json. The profile selects runtime workers
# and microbatch while global scenes/update remains 64 and LR is unchanged.
# Both entries execute this fixed queue layout:
bash ../noisemap32-dial/run.sh all --out "$OUT32" --seed 901931 --arms "$ARMS32" \
  --train-slots '0,1,2,3;4,5,6,7;8,9,10,11' --eval-devices '12,13,14,15' \
  --workers 4 --eval-workers 4 "${CACHE_ARGS32[@]}"
# Separate detached processes; the supervisor waits for the current node lock.
python -Bu ../noisemap32-dial/supervise32.py --env "$PRIVATE_ENV32" --out "$OUT32"
python -Bu ../noisemap32-dial/prefetch32.py --out "$OUT32" --arms "$ARMS32" --workers 8 --ahead 16
# Coordinator publication daemon, using the existing authenticated Git transport.
python -Bu ../noisemap32-dial/publish32.py --runtime "$RUNTIME32" --remote "$GIT_REMOTE32"
# Emit only already-written fixed counters from either node root.
bash ../noisemap32-dial/run.sh emit --out "$OUT32" --seed 901931 --dest "$RESULTS32/data/$NODE32"
# Fixed runtime observation on each node during the continuing formal run.
python -Bu ../noisemap32-dial/sample_util32.py --out "$OUT32/util-v4-90s" --seconds 90 --interval 0.2
