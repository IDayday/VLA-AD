from pathlib import Path
import numpy as np
from residual_panel import ROOT,read
from pack_labels import atomic_json
from temporal_images import CACHE

ref=ROOT/'cache/temporal-images-fixture/rank-00'
with np.load(ref/'camera.npz') as z:
    locations={int(i):j for j,i in enumerate(z['indices'])};rig=z['earlier'];old=z['previous_camera']
source=np.load(ref/'previous.npy',mmap_mode='r');tested=set()
for rank in range(16):
    folder=CACHE/'TRAIN-20k'/f'rank-{rank:02d}'
    with np.load(folder/'camera.npz') as z:
        feat=np.load(folder/'previous.npy',mmap_mode='r')
        for j,i in enumerate(z['indices']):
            if i not in locations:continue
            l=locations[i]
            if not (np.array_equal(feat[j],source[l]) and np.array_equal(rig[l],z['earlier'][j])
                    and np.array_equal(old[l],z['previous_camera'][j])):raise ValueError('Temporal DSW/DLC observation mismatch')
            tested.add(int(i))
if tested!=set(locations) or any(read(CACHE/s/'PASS.json')['world']!=16 for s in ('TRAIN-20k','TUNE-dev')):
    raise ValueError('Incomplete cross-device temporal acceptance')
atomic_json(CACHE/'DSW-PARITY.json',{'status':'PASS','rows':len(tested),'grid_max_error':0,'calibration_max_error':0,'full_training':20000,'development':1577,'world':16})
