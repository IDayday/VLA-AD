#!/bin/bash
set -eu
src=$PWD
root=/mnt/data/WorldEngine
out=$src/work/check-part009
mkdir "$out";cd "$out"
unset PYTHONPATH WE_ASSETS WE_CHECKPOINT_ROOT WORLDENGINE_ROOT WE_DEV_OVERLAY
export WE_WORK="$out/cache"
token=6a6362156db75390
"$root/bin/we" convert navtest --tokens "$token" --out "$out/rebuilt"
python3 -B - "$root" "$token" <<'PY'
import pickle,sys,numpy as np
from pathlib import Path
r,t=sys.argv[1:]
sys.path[:0]=[r+'/runtime/'+s for s in ['geometry','deps','common','navsim2']]
def scene(p):
    with p.open('rb') as f:return next(iter(pickle.load(f).values()))
a=scene(Path(r)/'data/sim_engine/scenarios/original/navtest/chunks'/(t+'.pkl'))
b=scene(Path('rebuilt')/(t+'.pkl'))
assert a['log_length']==b['log_length']==24 and a['id']==b['id']
assert a['metadata']['nuplan_lidar_pc_tokens']==b['metadata']['nuplan_lidar_pc_tokens']
assert a['metadata']['digitaltwin_asset_id']==b['metadata']['digitaltwin_asset_id']
assert a['object_track'].keys()==b['object_track'].keys()
for k in a['object_track']:
    for fld in ['position','heading','velocity']:
        np.testing.assert_allclose(a['object_track'][k]['state'][fld],b['object_track'][k]['state'][fld],rtol=0,atol=1e-7,equal_nan=True)
print('rebuilt 24 frames and matched tracks',len(a['object_track']))
PY
test -f "$src"/work/team-final-*/driving/complete.json
"$root/bin/we" drive --split navtest --scene "$out/rebuilt/$token.pkl" --planner "$root/examples/constant_speed.py" --native --steps 8 --mode R --out "$out/driving"
python3 -B - "$src" <<'PY'
import json,sys
from pathlib import Path
record=json.load(open('driving/complete.json'))
assert record['frames']==12 and record['images']==96 and record['native'] and record['plans']==8
record.pop('poses',None)
record.update(matched_tracks=True)
(Path(sys.argv[1])/'receipts/part009-live.json').write_text(json.dumps(record,indent=1))
print(record)
PY
