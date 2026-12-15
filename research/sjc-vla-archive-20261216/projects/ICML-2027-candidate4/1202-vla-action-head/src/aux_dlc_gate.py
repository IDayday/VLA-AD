"""Compare 16 physical-device optimizer runs to the nine DSW reference objectives."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from score_pack import digest
from train_direct import dump


def read(p):return json.loads(p.read_text())


def main():
    recipe=Path('config/aux-preference-smoke.json')
    modes=read(recipe)['trials']
    root=Path('runtime/aux_preference_16_gate')
    root.mkdir(parents=True,exist_ok=True)
    reference=Path('runtime/aux_preference_dsw_grid_v2')
    devices=os.getenv('CUDA_VISIBLE_DEVICES',','.join(map(str,range(16)))).split(',')
    if len(set(devices))!=16 or len(devices)!=16 or len(modes)!=9:raise ValueError('Expected 16 devices and nine registered objectives')
    def run(rank):
        name=modes[rank%len(modes)]['name'];out=root/f'card-{rank:02d}'/name
        out.parent.mkdir(exist_ok=True)
        if not (out/'complete.json').exists():
            with (out.parent/'training.log').open('w') as f:
                subprocess.run([sys.executable,'-B','-u','src/aux_preference_train.py','--recipe',str(recipe),'--trial',name,'--out',str(out)],
                               env={**os.environ,'CUDA_VISIBLE_DEVICES':devices[rank]},stdout=f,stderr=subprocess.STDOUT,check=True)
        a,b=(read(folder/'TUNE-plans.json') for folder in (reference/name,out))
        if set(a)!=set(b) or len(a)!=64:raise ValueError(f'Missing real gate inputs at {rank}')
        xy=np.linalg.norm(np.array([a[k] for k in sorted(a)])[:,:,:2]-np.array([b[k] for k in sorted(b)])[:,:,:2],axis=-1)
        maximum=float(xy.max());rms=float(np.sqrt((xy**2).mean()))
        if rms>.01 or maximum>.05:raise ValueError(f'Failed actual GPU/DSW trajectory check for {rank}: {rms}, {maximum}')
        return {'rank':rank,'device':devices[rank],'mode':name,'scenes':len(a),'rms_xy_m':rms,'max_xy_m':maximum,'training_receipt_sha256':digest(out/'complete.json')}
    with ThreadPoolExecutor(16) as pool:proof=list(pool.map(run,range(16)))
    dump(Path('records/aux-preference-16-gate.json'),{'devices':16,'distinct_objectives':9,'recipe_sha256':digest(recipe),'comparisons':proof})
    print('Verified 16 actual device runs against the nine DSW references',flush=True)


if __name__=='__main__':main()
