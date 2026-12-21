"""Check the actual cache receipt and generator source, and the schema of stored replay labels."""
import os,json,hashlib
from pathlib import Path
import numpy as np
root=Path(os.environ['TRAIN_FEATURES'])
contract=json.loads((root.parent/'contract.json').read_bytes())
receipt=json.loads((root/'COMPLETE.json').read_bytes())
sha=lambda x:hashlib.sha256(x).hexdigest()
identity=sha(json.dumps(contract,sort_keys=True,separators=(',',':')).encode())
assert identity==receipt['config_identity'] and receipt['samples']==103288
files={}
for name in ('data','runtime','contract','pipeline'):
    rel='research/stage2_optimized_gt/'+name+'.py'
    b=(root.parents[1]/'source'/rel).read_bytes()
    assert sha(b)==contract['source_files'][rel]
    files[name]=sha(b)
    if name=='data':
        assert b'frame = frames[current]' in b and b'frame["cams"]["CAM_F0"]' in b
    if name=='runtime':
        assert b'row["image_relative"]' in b and b'for j in range(4)' in b
scorer=Path(os.environ['G'])/'navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py'
raw=scorer.read_bytes()
assert all(x in raw for x in (b'_collision_time_idcs',b'_ttc_time_idcs',b'NON_DRIVABLE_AREA'))
labels=list((Path(os.environ['R24'])/'fresh').glob('score-*.npz'))
assert len(labels)==65
n=0
for f in labels:
    with np.load(f,allow_pickle=False) as d:
        assert sorted(d.files)==['checked','outcome_sha','raw_sha','row','y']
        assert d['y'].shape==(len(d['row']),16,9)
        n+=len(d['row'])
assert n==16384
print(json.dumps(dict(samples=receipt['samples'],config_sha256=identity,source_sha256=files,
                     camera='current CAM_F0',ego_history_steps=4,scorer_sha256=sha(raw),
                     fresh_rows=n,fresh_files=len(labels),metrics_per_slot=9,event_times_in_fresh=False),indent=1))
