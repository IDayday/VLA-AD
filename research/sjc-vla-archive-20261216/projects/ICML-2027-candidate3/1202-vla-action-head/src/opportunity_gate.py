"""Replay the real-input DSW update on every allocated device before the main fit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

from pack_labels import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=16 or len(devices)!=16:raise ValueError('Expected a real 16-device allocation')
    children=[]
    for i,dev in enumerate(devices):
        dest=out/f'rank-{i:02d}'
        dest.mkdir(exist_ok=True)
        log=(dest/'worker.log').open('a')
        cmd=[sys.executable,'-B','-u',str(ROOT/'src/opportunity_train.py'),'--data',str(ROOT/'evidence/opportunity-smoke'),
             '--out',str(dest),'--epochs','2','--batch','1','--smoke','--rank','12']
        children.append((dest,subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':dev},stdout=log,stderr=subprocess.STDOUT),log))
    expected=ROOT/'runs/opportunity-dsw/all_focused-s1202'
    outputs=[]
    for dest,proc,log in children:
        status=proc.wait()
        log.close()
        if status:raise RuntimeError(f'Gate failed {dest}')
        path=dest/'all_focused-s1202'
        with np.load(expected/'val.npz') as ref,np.load(path/'val.npz') as trial:
            for field in ('token','ids','readout','actual','R','D','G'):
                if not np.array_equal(ref[field],trial[field]):raise ValueError(f'Gate input mismatch {field}')
            error=float(np.max(np.abs(trial['values']-ref['values'])))
            pid=[(z['values'].mean(-1)+.025*z['logprior'][:,None]).argmax(-1) for z in (trial,ref)]
            if error>1.e-4 or not np.array_equal(*pid):raise ValueError(f'Gate predictions changed at {dest}: {error}')
        outputs.append({'rank':dest.name,'max_abs_error':error,'matched_readouts':len(pid[0][0])})
    atomic_json(out/'PASS.json',{'status':'PASS','devices':outputs,'input':'three native TRAIN observations; one for each role in the engineering fixture'})


if __name__=='__main__':main()
