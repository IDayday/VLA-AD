"""Replay one matched development checkpoint or fusion on each of eight assigned accelerators."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from cotrain_formal import directory,training
from residual_panel import read,sha
from pack_labels import atomic_json


def run(a):
    root=directory(a.scale);specs=read(root/'policies.json')['policies'];cfg=sha(root/'policies.json')
    cases=[s for s in specs if s['name'].endswith('-s1202') or s['name'].endswith('-ensemble')]
    out=root/'target-replay';out.mkdir(exist_ok=True)
    if a.rank is not None:
        import torch
        from deploy_policy import FrozenPolicy
        from panel_inference import Observations
        torch.set_num_threads(1)
        s=cases[a.rank];recipe=s['name'].removeprefix('cotrain-').rsplit('-',1)[0]
        with np.load(training(a.scale)/(recipe+'-s1202')/'all.npz') as z:
            tokens=z['token'][:48];original=z['action_id'][:48]
        model=FrozenPolicy(s,'cuda:0');ids=Observations('front','TUNE').predict(model,tokens,48)
        if s['name'].endswith('-s1202') and not np.array_equal(ids,original):raise ValueError('Prior development decision mismatch')
        if len(ids)!=48 or (ids<0).any() or (ids>=1024).any():raise ValueError('Outside 1024-action dictionary')
        atomic_json(out/f'rank-{a.rank}.json',{'status':'PASS','specs':cfg,'policy':s['name'],'ids':ids.tolist()})
        return
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=8 or len(set(devices))!=8:raise ValueError('Eight assigned ranks required for eight policy fixtures')
    jobs=[]
    for i,dev in enumerate(devices):
        log=(out/f'rank-{i}.log').open('a')
        jobs.append((subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--scale',a.scale,'--rank',str(i)],
            env={**os.environ,'CUDA_VISIBLE_DEVICES':dev},stdout=log,stderr=subprocess.STDOUT),log))
    rc=[]
    for job,log in jobs:rc.append(job.wait());log.close()
    if any(rc):raise RuntimeError(f'Failed physical policy replay {rc}')
    if any(read(out/f'rank-{i}.json')['specs']!=cfg for i in range(8)):raise ValueError('Incomplete cross-check')
    atomic_json(root/'TARGET-PASS.json',{'status':'PASS','rows_per_policy':48,'world':8,'policies':8,'signature':cfg})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scale',required=True);p.add_argument('--rank',type=int);run(p.parse_args())
