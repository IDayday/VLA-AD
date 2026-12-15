"""Compare the two visual treatments and verify the four-frame limitation."""
from pathlib import Path
import json
import numpy as np
import torch
from navsim_data import observation,load,resample

task=Path(__file__).resolve().parents[1]; index=task/'work/index'
token,log,i=json.loads((index/'TRAIN.json').read_bytes())[0]
root,frames,inputs=load(index/f'{log}.inputs.pkl')
poses,command=inputs[i]
common=(root,[frames[k] for k in range(i-3,i+1)],poses,command)
a,b=[observation(*common,wide,{}) for wide in (False,True)]
assert a['image_frames'].shape[0]==22 and a['ego_history_xyz'].shape==(1,20,3)
np.testing.assert_allclose(a['ego_history_xyz'][0,[4,9,14,19],:2],poses[:,:2],atol=1e-6)
assert a['absolute_timestamps'].max()==0 and a['absolute_timestamps'].min()==-1500000
equal={}
for cam in [0,1,2,3,5,6]:
    mask=a['camera_indices']==cam
    equal[cam]=torch.equal(a['image_frames'][mask],b['image_frames'][mask])
assert equal=={0:False,1:False,2:False,3:True,5:True,6:True}
assert torch.equal(a['ego_history_rot'],b['ego_history_rot'])
ts,labels=load(index/f'{log}.targets.pkl')[i]
assert ts[-1]>=6400000
xyz,rot=resample(ts,labels,np.arange(1,65)*100000)
assert xyz.shape==(1,64,3) and rot.shape==(1,64,3,3)
print(json.dumps(dict(token=token,same_images=equal,history=20,future=64,nav=a['nav_text'],slots=a['image_frames'].shape,stamps=a['absolute_timestamps'].tolist()),indent=2))
