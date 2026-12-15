"""Invoke the NAVSIM AbstractAgent entry point independently for every designated request."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from credit_inertia_agentinput_export import requests
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha

BASE=ROOT/'runs/standalone-agent-v1'


def rank(a):
    from standard_driving_agent import FourFrameDrivingAgent
    from credit_inertia_agentinput_export import load_request
    sys.path.insert(0,str(ROOT/'cache/vlm-deps'))
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=requests(a.scope);idx=np.array_split(np.arange(len(rows)),a.world)[a.rank]
    agent=FourFrameDrivingAgent(runtime=a.out/f'runtime-{a.rank:02d}',head_rows=a.head_rows);agent.initialize()
    vocab=agent.tracker.vocabulary.astype(np.float32)
    reverse={}
    for i,item in enumerate(vocab):reverse.setdefault(item.tobytes(),[]).append(i)
    source=ROOT/'cache/agentinput-inertia-v1'/a.scope/'predictions'
    orders=list(range(len(idx)))
    if a.fixture:orders=orders[::-1]
    predictions={};elapsed={}
    for j in orders:
        r=rows[int(idx[j])];inp,_=load_request(r)
        if any(v.camera_path is not None for cam in inp.cameras for v in vars(cam).values()):raise ValueError('Paths entered the single-request policy')
        torch.cuda.synchronize();start=time.perf_counter()
        traj=agent.compute_trajectory(inp)
        torch.cuda.synchronize();elapsed[j]=time.perf_counter()-start
        p=np.asarray(traj.poses,dtype=np.float32)
        if p.shape!=(40,3) or abs(traj.trajectory_sampling.interval_length-.1)>1e-12:raise ValueError('Wrong official trajectory interface')
        predictions[j]=(reverse[p.tobytes()][0],p)
    tokens=np.array([rows[i]['token'] for i in idx]);actions=np.array([predictions[j][0] for j in range(len(idx))])
    poses=np.stack([predictions[j][1] for j in range(len(idx))])
    receipt=a.out/f'rank-{a.rank:02d}.npz'
    np.savez_compressed(receipt,index=idx,token=tokens,action_id=actions,poses=poses,seconds=np.array([elapsed[j] for j in range(len(idx))]))
    proof=read(source/'PASS.json')
    with np.load(source/'history-previous-vla.npz') as z:
        ref={k:(int(i),p) for k,i,p in zip(z['token'],z['action_id'],z['poses'],strict=True)}
    equal=np.array([np.array_equal(p,ref[t][1].astype(np.float32)) for p,t in zip(poses,tokens,strict=True)])
    atomic_json(receipt.with_suffix('.json'),{'status':'PASS','scope':a.scope,'rows':len(tokens),'source':sha(receipt),
                'head_rows':a.head_rows,'reference':sha(source/'PASS.json'),'physical_matches':int(equal.sum()),'changed':tokens[~equal].tolist(),
                'unique_command_shapes':len(reverse),'device':torch.cuda.get_device_name(0),'archive_policy':proof['strict_beta']})
    print(a.rank,len(tokens),equal.sum(),flush=True)


def run(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=a.world or len(set(devices))!=a.world or (not a.fixture and a.world!=16):raise ValueError('Incorrect accelerator binding')
    jobs=[]
    for i,d in enumerate(devices):
        f=(a.out/f'log-{i:02d}.txt').open('a');j=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(i)],
            env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=f,stderr=subprocess.STDOUT);jobs.append((j,f))
    codes=[]
    for j,f in jobs:codes.append(j.wait());f.close()
    if any(codes):raise RuntimeError(f'Actual official agent failure {codes}')
    blocks=[];equal=0;changed=[]
    for i in range(a.world):
        f=a.out/f'rank-{i:02d}.npz';r=read(f.with_suffix('.json'))
        if sha(f)!=r['source'] or r['head_rows']!=a.head_rows:raise ValueError('Changed execution record')
        equal+=r['physical_matches'];changed.extend(r['changed'])
        with np.load(f) as z:blocks.append({k:z[k] for k in z.files})
    data={k:np.concatenate([r[k] for r in blocks]) for k in blocks[0]}
    np.testing.assert_array_equal(data['index'],np.arange(len(data['token'])))
    if len(set(data['token']))!=len(data['token']):raise ValueError('Duplicate requests')
    if a.fixture and len(changed)>0:raise ValueError(f'The four-request engineering fixture changed decisions {changed}')
    f=a.out/'standalone.npz';np.savez_compressed(f,token=data['token'],action_id=data['action_id'],poses=data['poses'])
    atomic_json(a.out/'policies.json',{'policies':[{'name':'standalone','path':str(f),'interval':.1,'sha256':sha(f)}]})
    atomic_json(a.out/'PASS.json',{'status':'PASS','scope':a.scope,'observations':len(data['token']),'world':a.world,'head_rows':a.head_rows,
            'identical_vs_batched':equal,'different_vs_batched':len(changed),'changed_tokens':changed,'beta':.005,
            'calls':'one official AbstractAgent.compute_trajectory per request, no previous call state','poses':sha(f),
            'weights_manifest':sha(ROOT/'deploy/spatial-policy.json'),'implementation':sha(ROOT/'src/standard_driving_agent.py'),
            'wall_time_per_request_ms':{n:float(np.quantile(1000*data['seconds'],q)) for n,q in [('median',.5),('p95',.95)]}})
    print(a.scope,len(data['token']),equal,len(changed),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);p.add_argument('--rank',type=int);p.add_argument('--world',type=int,default=16)
    p.add_argument('--head-rows',type=int,default=16);p.add_argument('--fixture',action='store_true');p.add_argument('--out',type=Path)
    a=p.parse_args();a.out=(a.out or BASE/a.scope).resolve();a.out.mkdir(exist_ok=True,parents=True)
    rank(a) if a.rank is not None else run(a)
