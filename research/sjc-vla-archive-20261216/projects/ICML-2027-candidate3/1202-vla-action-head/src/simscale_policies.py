"""Seal frozen planners and compare their complete commands on the same rendered inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

from deploy_policy import FrozenPolicy
from pack_labels import atomic_json
from simscale_panel import ROOT,PANEL

DEST=ROOT/'cache/simscale-policy-pilot'
CONTRACT=ROOT/'configs/simscale-policy-control.json'
FEATURES=ROOT/'cache/simscale-prefix-v1'


def read(p):return json.loads(p.read_bytes())


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def contract():
    source=ROOT/'configs/selection/public-development-r2.json'
    old={p['name']:p for p in read(source)['policies']}
    configs=read(ROOT/'configs/formal-controls-v1/policies.json')['policies']
    items=[dict(next(p for p in configs if p['name']==f'front--{k}-ensemble--direct-k64'),name=name) for k,name in
           [('executed-topk','direct-execution'),('nominal-topk','direct-nominal')]]
    for name,target in [('f64-et-ensemble','larger-execution'),('f16-exec-ensemble','cover-execution')]:
        items.append(old[name]|{'name':target})
    for name in ('state-only','imitation'):
        weights=ROOT/'runs/head-factorial-v1'/f'{name}-s1202'/'epoch-016.pt'
        items.append(items[0]|{'name':name,'members':[{'weights':str(weights),'sha256':sha(weights),'seed':1202}]})
    weights=ROOT/'runs/clean-trials-v1/executed-dense-20k-s1202/best.pt'
    items.append({'name':'independent-dictionary','kind':'clean','budget':1024,'prior':.025,
                  'geometry_file':str(ROOT/'cache/clean-execution/geometry.npz'),
                  'members':[{'weights':str(weights),'sha256':sha(weights),'seed':1202}]})
    items.append({'name':'constant-velocity','kind':'kinematic','members':[]})
    doc={'scope':'original TRAIN parents only; deterministic one-step policies; all learning heads predate this synthetic panel',
         'panel_sha256':sha(PANEL),'fixed_policies':items,
         'reserved_family':'independent-dictionary','sensitivity':'constant-velocity',
         'origin_public_codebook_fitting_logs':'unknown; independent-dictionary uses only the 85813 original TRAIN trajectories'}
    if CONTRACT.exists() and read(CONTRACT)!=doc:raise ValueError('Changed synthetic policy lineup')
    if not CONTRACT.exists():atomic_json(CONTRACT,doc)
    print(sha(CONTRACT),flush=True)


def worker(args,spec,side):
    rows=read(PANEL)['rows']
    per=(len(rows)+1)//2
    ids=np.arange(side*per,min((side+1)*per,len(rows)))
    if args.smoke:ids=ids[:32]
    prefix=np.load(FEATURES/'prefix.npy',mmap_mode='r')
    aux=np.load(FEATURES/'aux.npy',mmap_mode='r')
    dest=args.out/spec['name']
    dest.mkdir(parents=True,exist_ok=True)
    if spec['kind']=='kinematic':
        step=.5
        t=np.arange(1,9,dtype=np.float32)*step
        poses=np.zeros((len(ids),8,3),dtype=np.float32)
        poses[:,:,0]=np.maximum(aux[ids,16:17],0)*t
        selected=np.full(len(ids),-1,dtype=np.int32)
    else:
        policy=FrozenPolicy(spec,'cuda:0')
        step=policy.interval
        decisions=[]
        for j in range(0,len(ids),32):
            ix=ids[j:j+32]
            with torch.inference_mode():
                selected,_=policy.decide(torch.from_numpy(prefix[ix]).to('cuda:0'),torch.from_numpy(aux[ix]).to('cuda:0'))
            decisions.append(selected.cpu().numpy())
        selected=np.concatenate(decisions)
        poses=policy.commands[torch.as_tensor(selected,device='cuda:0')].float().cpu().numpy()
    if not np.isfinite(poses).all():raise ValueError('Nonfinite submitted motion')
    path=dest/f'side-{side}.npz'
    temp=path.with_suffix('.pending.npz')
    np.savez_compressed(temp,ix=ids,poses=poses,action_id=selected,interval=step)
    temp.replace(path)


def full(a,docs):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=16 or len(set(devices))!=16:raise ValueError('Need all sixteen assigned devices')
    if sha(PANEL)!=docs['panel_sha256'] or read(FEATURES/'PASS.json')['panel_sha256']!=sha(PANEL):
        raise ValueError('Different synthetic source')
    rows=read(PANEL)['rows']
    if list(np.load(FEATURES/'tokens.npy'))!=[r['uid'] for r in rows]:raise ValueError('Synthetic input order changed')
    jobs=[]
    for i,dev in enumerate(devices):
        log=(a.out/f'worker-{i:02d}.log').open('a')
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker','--rank',str(i),'--out',str(a.out)]
        jobs.append((subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':dev},stdout=log,stderr=subprocess.STDOUT),log))
    failed=[]
    for k,(proc,log) in enumerate(jobs):
        if proc.wait():failed.append(k)
        log.close()
    if failed:raise RuntimeError(f'Unfinished synthetic policy ranks {failed}')
    desc=[]
    for spec in docs['fixed_policies']:
        target=a.out/spec['name']
        with np.load(target/'side-0.npz') as a0,np.load(target/'side-1.npz') as a1:
            ix=np.r_[a0['ix'],a1['ix']]
            if not np.array_equal(ix,np.arange(len(rows))) or a0['interval']!=a1['interval']:
                raise ValueError('Synthetic policy coverage incomplete')
            path=target/'decisions.npz'
            temp=path.with_suffix('.pending.npz')
            np.savez_compressed(temp,uid=np.asarray([r['uid'] for r in rows]),action_id=np.r_[a0['action_id'],a1['action_id']],
                                poses=np.concatenate([a0['poses'],a1['poses']]),interval=a0['interval'])
            temp.replace(path)
        desc.append({'name':spec['name'],'path':str(path),'sha256':sha(path)})
    fixture=ROOT/'evidence/simscale-policy-fixture/direct-execution/side-0.npz'
    with np.load(fixture) as ref,np.load(a.out/'direct-execution/decisions.npz') as actual:
        ix=ref['ix']
        if not all(np.array_equal(actual[k][ix],ref[k]) for k in ('poses','action_id')):
            raise ValueError('Actual-card synthetic actions differ from the DSW fixture')
    atomic_json(a.out/'PASS.json',{'status':'PASS','rows':len(rows),'policies':desc,'contract_sha256':sha(CONTRACT),
                                   'dsw_action_rows':len(ix)})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('seal','full','worker'))
    p.add_argument('--rank',type=int)
    p.add_argument('--out',type=Path,default=DEST)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    a.out=a.out.resolve()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.action=='seal':contract()
    else:
        doc=read(CONTRACT)
        if a.action=='worker':worker(a,doc['fixed_policies'][a.rank//2],a.rank%2)
        else:full(a,doc)
