"""Reference check of score sensitivity. Apply an observed straight-line rollout to its actual states."""
from pathlib import Path
import json,pickle,numpy as np,sys
from pyquaternion import Quaternion
root=Path('work/first-drive-r3')
path=next((root/'openscene_format/meta_datas').glob('*.pkl'))
with path.open('rb') as f:m=pickle.load(f)
row=json.loads((root/'plans.json').read_text())[0]
ref=np.array([x['ego2global_translation'][:2] for x in m])
yaw=np.array([Quaternion(x['ego2global_rotation']).yaw_pitch_roll[0] for x in m])
R=np.array([[np.cos(yaw[3]),-np.sin(yaw[3])],[np.sin(yaw[3]),np.cos(yaw[3])]])
local=(ref[4:]-ref[3])@R
angle=np.unwrap(yaw)[4:]-np.unwrap(yaw)[3]
orig=np.array(row['poses'])
print('pose delta',np.max(np.abs(orig[:,:2]-local)),np.max(np.abs(orig[:,2]-angle)))
assert len(m)==12 and np.isfinite(local).all()
for tag,poses in [('selected',orig),('deviate',orig+np.stack([np.zeros(8),np.arange(1,9)**2*.6,np.arange(1,9)*.15],axis=1))]:
    Path('work/check-'+tag+'.json').write_text(json.dumps([dict(row,poses=poses.tolist())]))
