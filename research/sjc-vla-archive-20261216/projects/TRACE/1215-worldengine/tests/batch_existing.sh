#!/bin/bash
set -eu
root=${WE_TEST_ROOT:-/mnt/data/WorldEngine}
out=$PWD/work/batch-team-${1:?}
mkdir "$out"; cd "$out"
unset PYTHONPATH WE_ASSETS WE_CHECKPOINT_ROOT WORLDENGINE_ROOT WE_DEV_OVERLAY
export WE_WORK="$out/cache"
"$root/bin/we" inventory navtrain --subset train --steps 8 --limit 2 --manifest "$WE_WORK/manifest.txt"
for pass in 1 2; do
    "$root/bin/we" batch "$WE_WORK/manifest.txt" --devices 0 --split navtrain --native --planner "$root/examples/constant_speed.py" --out "$WE_WORK/batch"
done
python3 -B - <<'PY'
from pathlib import Path
import json
root=Path('cache/batch')
log=(root/'worker-0.log').read_text()
n=log.count(' resume')
reports=[json.load(x.open()) for x in root.glob('*/accepted.json')]
assert n==len(reports)==2
r={}
for report in reports:
    d=report['info']
    assert d['images']==96 and d['plans']==8 and report['spec']['native']
    r[d['scene']]=dict(images=d['images'],plans=d['plans'],seed=d['seed'],device=d['device'])
assert len(r)==2
res=dict(resumed=n,accepted=r)
Path('accepted.json').write_text(json.dumps(res,indent=1));print(res)
PY
