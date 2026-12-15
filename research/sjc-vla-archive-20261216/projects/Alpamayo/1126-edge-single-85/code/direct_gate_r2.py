"""Verify that the archived single-plan transformation is identical to fresh three-seed inference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import pickle
import subprocess
import sys
import numpy as np
from checkpoint import TASK,checked,digest,read,save,verify

NAME='v008-original-residual';FOLDER=checked(NAME)
sys.path.insert(0,str(FOLDER/'policy'))
from calibrate import ResidualHead
SEEDS=[20261121,20261122,20261123]
def manifest():
    rec=TASK/'records'/NAME/'direct'
    rec.mkdir(parents=True,exist_ok=True)
    rows=read(FOLDER/'training/confirm.json')
    ordered=sorted(rows,key=lambda r:hashlib.sha256(('edge85-hardware/'+r['token']).encode()).digest())
    chosen=[];logs=set()
    for c in ordered:
        if c['log_name'] in logs:continue
        logs.add(c['log_name']);chosen.append(c)
        if len(chosen)==32:break
    assert len(chosen)==32
    for label,selected in [('dsw',chosen[:3]),('dlc',chosen)]:
        path=rec/f'{label}.json'
        if path.exists() and read(path)!=selected:raise ValueError('Hardware cohort changed')
        if not path.exists():save(path,selected)
def run(mode):
    verify(NAME);manifest();rec=TASK/'records'/NAME/'direct';p=rec/f'{mode}.json';rows=read(p)
    root=TASK/'work'/f'direct-{mode}'/NAME;root.mkdir(parents=True,exist_ok=True)
    ranks=1 if mode=='dsw' else 16;cpus=sorted(os.sched_getaffinity(0))
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(set(devices))==len(devices)==ranks
    def compute(rank):
        with (root/f'rank-{rank:02}.log').open('a') as log:
            subprocess.run(['taskset','-c',','.join(map(str,cpus[rank::ranks])),sys.executable,'-B',TASK/'code/checkpoint.py',
                'run',NAME,p,root/'predictions','--rank',str(rank),'--ranks',str(ranks),'--seeds',*map(str,SEEDS)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[rank]),stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(ranks) as pool:list(pool.map(compute,range(ranks)))
    head=ResidualHead(FOLDER/'policy/head.npz');uuids=set();xy=yaw=0.
    for c in rows:
        token=c['token'];fresh=read(root/'predictions'/(token+'.json'));old=read(Path(c['prediction']))
        assert old['token']==fresh['token']==token and old['candidate_count']==fresh['candidate_count']==1
        assert old['seeds']==fresh['seeds']==SEEDS
        hist=pickle.loads(Path(c['raw_path']).read_bytes())[c['frame_index']-3:c['frame_index']+1]
        assert hist[-1]['token']==token
        replay=np.asarray([head(hist,np.asarray(plan)) for plan in old['plans']])
        delta=replay-np.asarray(fresh['plans'])
        xy=max(xy,float(np.linalg.norm(delta[:,:,:2],axis=2).max()))
        yaw=max(yaw,float(np.abs(np.arctan2(np.sin(delta[:,:,2]),np.cos(delta[:,:,2]))).max()))
        uuids.add(fresh['device'])
    if xy>.02 or yaw>.002 or len(uuids)!=ranks:raise ValueError((xy,yaw,len(uuids)))
    save(rec/f'{mode}-parity.json',dict(status='accepted',version=NAME,archive=digest(FOLDER/'CHECKPOINT.json'),
         manifest=digest(p),seeds=SEEDS,cases=len(rows),max_xy_m=xy,max_heading_rad=yaw,devices=sorted(uuids)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['manifest','dsw','dlc']);a=p.parse_args()
    manifest() if a.mode=='manifest' else run(a.mode)
