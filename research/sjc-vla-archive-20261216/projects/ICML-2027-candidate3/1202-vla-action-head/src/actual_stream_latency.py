"""Time real consecutive VLA decisions at both frozen online operating points, including transport of the issued command."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from credit_inertia_agentinput import OVERLAP_STEPS,model_inputs,tracker_state
from credit_inertia_agentinput_export import load_request,requests
from lazy_inertia import select
from pack_labels import atomic_json
from replan_latency import Engine
from residual_panel import ROOT,read,sha

MODES=('dense-.01','ordered-.01','dense-.04','ordered-.04')
REG=ROOT/'notes/truly-streaming-latency.md'


def sequences():
    grouped=defaultdict(list)
    for r in requests('TUNE-dev'):grouped[r['log_name']].append(r)
    seq=[]
    for name,rr in sorted(grouped.items()):
        rr=sorted(rr,key=lambda r:r['frame_index'])
        for i in range(len(rr)-7):
            block=rr[i:i+8]
            if [r['frame_index'] for r in block]==list(range(block[0]['frame_index'],block[0]['frame_index']+8)):
                seq.append(block);break
    if len(seq)<16:raise ValueError('Need 16 independently reset contiguous log segments')
    return seq[:16]


def command(engine,mode,inp,previous):
    now,_,state=model_inputs(inp);winner,ids,q=engine.current(now)
    if previous is None:return winner,0
    old=engine.tr.run(tracker_state(state[-2],prior=True),engine.tr.vocabulary[previous:previous+1])
    current=tracker_state(state[-1]);beta=float(mode.split('-')[1]);count=0
    def check(slots):
        nonlocal count
        tracks=engine.tr.run(current,engine.tr.vocabulary[ids[slots]]);count+=len(slots)
        return engine.tr.comfort_matrix(old,tracks,OVERLAP_STEPS)[0]
    if mode.startswith('dense'):
        ec=check(np.arange(len(ids)));pos=int((q.astype(float)+beta*np.log(.01+.99*ec)).argmax())
    else:pos,_=select(q,beta,check,4)
    return int(ids[pos]),count


@torch.inference_mode()
def rank(a):
    sys.path.insert(0,str(ROOT/'cache/vlm-deps'));torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    group=sequences()[a.rank];group=group[:4] if a.fixture else group
    e=Engine(a.out/f'runtime-{a.rank:02d}');prev={m:None for m in MODES};result=[]
    for j,r in enumerate(group):
        inp,_=load_request(r)
        if j==0:
            for i,m in enumerate(MODES):command(e,m,inp,None)
        act={};lag={};count={}
        for m in np.roll(MODES,-(j+a.rank)%len(MODES)):
            torch.cuda.synchronize();t0=time.perf_counter();y,n=command(e,m,inp,prev[m]);torch.cuda.synchronize()
            act[m]=y;lag[m]=time.perf_counter()-t0;count[m]=n
        for b in ('.01','.04'):
            if act['dense-'+b]!=act['ordered-'+b]:raise ValueError('Actual rolling outputs diverge')
        result.append({'token':r['token'],'previous':prev.copy(),'action':act,'seconds':lag,'current_tracks':count});prev=act
    atomic_json(a.out/f'rank-{a.rank:02d}.json',{'status':'PASS','rank':a.rank,'data':result,'device':torch.cuda.get_device_name(0)})


def launch(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=a.world or len(set(devices))!=a.world or not a.fixture and a.world!=16:raise ValueError('Wrong allocation')
    jobs=[]
    for i,d in enumerate(devices):
        log=(a.out/f'log-{i:02d}.txt').open('a')
        proc=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(i)],
                        env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT);jobs.append((proc,log))
    ks=[]
    for proc,log in jobs:ks.append(proc.wait());log.close()
    if any(ks):raise RuntimeError(f'Incomplete actual stream timing {ks}')
    arr=[];uniq=set()
    for i in range(a.world):
        d=read(a.out/f'rank-{i:02d}.json');rows=d['data']
        if d['rank']!=i or len(rows)!=(4 if a.fixture else 8):raise ValueError('Incomplete sequence')
        for j,r in enumerate(rows):
            if r['token'] in uniq or j and r['previous']!=rows[j-1]['action']:raise ValueError('Prior command is not the one actually issued')
            uniq.add(r['token'])
        arr+=rows[1:]
    stats={}
    for m in MODES:
        x=1000*np.array([r['seconds'][m] for r in arr]);stats[m]={'median_ms':float(np.median(x)),'p95_ms':float(np.quantile(x,.95)),
             'within_500ms':float(np.mean(x<=500)),'mean_current_tracks':float(np.mean([r['current_tracks'][m] for r in arr]))}
    atomic_json(a.out/'PASS.json',{'status':'PASS','world':a.world,'decoded_requests':len(uniq),'actual_predecessor_steps':len(arr),
          'dense_ordered_action_disagreements':0,'timing':stats,'source':sha(Path(__file__)),'registration':sha(REG)})
    print(len(uniq),len(arr),stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--world',type=int,default=16);p.add_argument('--rank',type=int);p.add_argument('--fixture',action='store_true')
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(exist_ok=True,parents=True)
    rank(a) if a.rank is not None else launch(a)
