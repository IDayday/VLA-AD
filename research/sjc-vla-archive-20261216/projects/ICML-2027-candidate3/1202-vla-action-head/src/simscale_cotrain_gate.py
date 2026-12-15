"""Verify the actual synthetic-replay training update on each allocated accelerator."""
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from pack_labels import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def main():
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=16 or len(set(devices))!=16:raise ValueError('Need an actual full-card gate')
    parent=ROOT/'runs/simscale-cotrain-gate'
    parent.mkdir(parents=True,exist_ok=True)
    base=ROOT/'runs/simscale-cotrain-fixture/synthetic_both-s1202'
    jobs=[]
    for i,device in enumerate(devices):
        dest=parent/f'rank-{i:02d}';dest.mkdir(exist_ok=True)
        log=(dest/'log.txt').open('a')
        cmd=[sys.executable,'-B','-u',str(ROOT/'src/simscale_cotrain.py'),'--smoke','--rank','12','--epochs','2',
             '--batch-real','32','--batch-extra','8','--out',str(dest)]
        jobs.append((dest,subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':device},stdout=log,stderr=subprocess.STDOUT),log))
    ranks=[]
    for dest,worker,log in jobs:
        status=worker.wait();log.close()
        if status:raise RuntimeError(f'Failed {dest}')
        for menu in ('menu','all'):
            path=menu+'.npz'
            with np.load(base/path) as original,np.load(dest/'synthetic_both-s1202'/path) as target:
                if not all(np.array_equal(original[k],target[k]) for k in ('token','poses','action_id')):
                    raise ValueError(f'DSW and DLC differ in {dest.name}/{menu}')
        ranks.append(dest.name)
    atomic_json(parent/'PASS.json',{'status':'PASS','ranks':ranks,'inference_modes':['menu','all'],'dev_rows_per_device':16})


if __name__=='__main__':main()
