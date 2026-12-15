"""Bind the two extra current-camera feature streams to the same training-side cohort as f003."""
from pathlib import Path
import json
import subprocess
from checkpoint import TASK,read,save,digest,now
from final_round2 import submit
d=TASK/'fits/f007-three-views';parent=TASK/'fits/f003-vision';r=TASK/'records/f007-three-views';r.mkdir(exist_ok=True)
gate=TASK/'work/f007-sides-smoke/rank-00/ACCEPTED.json'
assert read(gate)['status']=='accepted' and read(gate)['rows']==4 and read(gate)['source']==digest(d/'side_features.py')
sources=[d/f for f in ('extract.py','distributed.py','front_features.py','side_features.py','run.sh','train.py','visual_head.py')]
spec=r/'SOURCE.json'
info=dict(fit='f007-three-views',deployment_parent='v010-original-visual',trajectory_parent='v009-original-large',files={f.name:digest(f) for f in sources},
  change='Relative to the front-camera head, add current CAM_L0 and CAM_R0 visual features using the same frozen Edge encoder and the same training split. No additional trajectory prediction.',
  train_sha256=digest(TASK/'checkpoints/v009-original-large/training/train.json'),development_sha256=digest(parent/'development.json'))
if not spec.exists():save(spec,dict(info,time=now()));spec.chmod(0o444)
else:assert all(v==read(spec)[k] for k,v in info.items())
for f in sources:f.chmod(0o444)
for stage in ('gate','development'):
    prefix='edge85-f007-sides-'
    submit(prefix+stage,'edge85-surround',r,[d/'distributed.py',stage],
           [spec,*(d/f for f in ('distributed.py','extract.py','front_features.py','side_features.py','run.sh')),parent/(stage+'.json')],
           16,112,384,6,statuses=[gate if stage=='gate' else TASK/'work/f007-sides/gate/ACCEPTED.json'],
           after=[] if stage=='gate' else [prefix+'gate'])
