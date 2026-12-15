"""Sixteen independent, paired training runs share one explicitly allocated node."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from pack_labels import atomic_json

ROOT=Path(__file__).resolve().parents[1]

def configs():
    runs=[]
    for seed in (1202,1203,1204):
        for geometry,selection in [('nominal','topk'),('executed','topk'),('nominal','nominal'),('executed','executed')]:
            runs.append((f'{geometry}-{selection}-s{seed}',{'geometry':geometry,'selection':selection},seed))
    runs.extend([
        ('fixed-executed-s1202',{'geometry':'fixed','selection':'executed'},1202),
        ('executed-nominal-s1202',{'geometry':'executed','selection':'nominal'},1202),
        ('state-only-s1202',{'geometry':'executed','selection':'executed','ego_only':True},1202),
        ('imitation-s1202',{'geometry':'nominal','selection':'topk','loss':'imitation'},1202)])
    return runs


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['gate','train'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--batch',type=int,default=64)
    args=p.parse_args()
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=16 or len(devices)!=16:
        raise ValueError('Requires 16 unique assigned accelerators')
    args.out.mkdir(exist_ok=True,parents=True)
    if args.mode=='train':
        gate=json.loads((ROOT/'runs/head-real16/PASS.json').read_text())
        if gate['status']!='PASS':raise ValueError('Missing real-node feature/action consistency')
    workers=[]
    for rank,(name,config,seed) in enumerate(configs()):
        out=args.out/name;out.mkdir(exist_ok=True)
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[rank]
        cmd=[sys.executable,'-B','-u',str(ROOT/'src/train_head.py')]
        if args.mode=='gate':
            cmd+=['infer','--data',str(ROOT/'cache/corpus-gate/TRAIN'),'--weights',str(ROOT/'runs/head-dsw-smoke/epoch-002.pt'),
                  '--out',str(out/'check.npz'),'--eval-batch','32','--audit']
        else:
            configpath=out/'model-config.json'; atomic_json(configpath,config)
            cmd+=['train','--config',str(configpath),'--seed',str(seed),'--out',str(out),'--epochs',str(args.epochs),'--batch',str(args.batch)]
        log=(out/'launch.log').open('a');worker=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        workers.append((name,worker,log))
    failures={}
    active=dict((name,p) for name,p,_ in workers)
    while active:
        for name,proc in list(active.items()):
            code=proc.poll()
            if code is not None:
                active.pop(name)
                if code:failures[name]=code
        if active:time.sleep(2)
    for _,_,log in workers:log.close()
    if failures:raise RuntimeError(f'Failed workers: {failures}')
    if args.mode=='gate':
        ref=np.load(ROOT/'runs/head-dsw-smoke/check.npz')
        for name,_,_ in workers:
            with np.load(args.out/name/'check.npz') as pred:
                for key in ('token','poses','action_id'):
                    if not np.array_equal(ref[key],pred[key]):raise ValueError(f'{key} disagrees for {name}')
        ref.close()
    atomic_json(args.out/'PASS.json',{'status':'PASS','workers':len(workers),'mode':args.mode,'names':[r[0] for r in workers]})

if __name__=='__main__':main()
