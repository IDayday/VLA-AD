"""Materialize frozen pre-inertia candidate scores without simulator outcomes or previous decisions."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

from pack_labels import atomic_json
from policy_credit_assess import RUN,OUT,SEEDS
from policy_credit_panel import BASE
from policy_credit_train import CreditHead,motion_features
from residual_panel import ROOT,read,sha

FAMILIES=('joint','noec','incoming','incoming2','slot','random')
CACHE=ROOT/'cache/credit-action-scores-v1'


@torch.inference_mode()
def part(a):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    reg=OUT/'selection.json';choices=read(reg)['winner']
    folder=BASE/a.split/f'rank-{a.rank:02d}'
    receipt=read(folder/'PASS.json')
    if sha(folder/'menu.npz')!=receipt['menu_sha256']:raise ValueError('Invalid action menu')
    with np.load(folder/'menu.npz') as z:ix=z['indices'];tok=z['token'];base=z['base'];ids=z['ids']
    ft=torch.as_tensor(np.load(folder/'features.npy',mmap_mode='c'),device='cuda:0')
    motion=torch.as_tensor(motion_features(),device='cuda:0')
    mid=torch.as_tensor(ids.astype(np.int64),device='cuda:0')
    name=['base'];scores=[base]
    checks={}
    for fam in FAMILIES:
        values=[]
        for seed in SEEDS:
            here=RUN/f'{fam}-s{seed}';ck=here/'head.pt';prop=read(here/'PASS.json')
            if sha(ck)!=prop['weights_sha']:raise ValueError('Frozen fitted model hash changed')
            net=CreditHead().to('cuda:0').eval()
            net.load_state_dict(torch.load(ck,weights_only=False,map_location='cpu')['model'],strict=True)
            chunks=[]
            for start in range(0,len(ix),64):
                sl=slice(start,start+64)
                with torch.autocast('cuda',dtype=torch.bfloat16):d,_=net(ft[sl],motion[mid[sl]])
                chunks.append(d.cpu().numpy())
            delta=np.concatenate(chunks);values.append(delta)
            name.append(f'{fam}-s{seed}');scores.append(base+choices[fam]['alpha']*delta)
            checks[name[-1]]=prop['weights_sha']
        name.append(fam+'-ensemble');scores.append(base+choices[fam+'-ensemble']['alpha']*np.mean(values,axis=0))
    p=a.out/f'rank-{a.rank:02d}.npz';tmp=p.with_suffix('.pending.npz')
    arr=np.stack(scores)
    np.savez(tmp,index=ix,token=tok,ids=ids,name=name,score=arr);tmp.replace(p)
    if a.check:
        previous=ROOT/'runs/policy-credit-real-v1/TUNE-dev'
        for i,n in enumerate(name):
            with np.load(previous/('credit-'+n+'.npz')) as z:
                np.testing.assert_array_equal(z['token'][ix],tok)
                np.testing.assert_array_equal(z['action_id'][ix],ids[np.arange(len(ix)),arr[i].argmax(1)])
    atomic_json(p.with_suffix('.json'),{'status':'PASS','sha256':sha(p),'rows':len(ix),'verified_against_original':a.check,
                'selection':sha(reg),'feature':sha(folder/'PASS.json'),'models':checks})


def launch(a):
    dev=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(dev)!=16 or len(set(dev))!=16:raise ValueError('Expected full 16 ranks')
    jobs=[]
    for r,d in enumerate(dev):
        log=(a.out/f'worker-{r:02d}.log').open('a')
        jobs.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(r)],
                          env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for p,l in jobs:codes.append(p.wait());l.close()
    if any(codes):raise RuntimeError(f'Score export failed {codes}')
    record=[];rows=[];expected=None
    for r in range(16):
        f=a.out/f'rank-{r:02d}.npz';s=read(f.with_suffix('.json'))
        if s['sha256']!=sha(f):raise ValueError('Invalid score export')
        with np.load(f) as z:
            if expected is None:expected=z['name']
            np.testing.assert_array_equal(z['name'],expected);rows.extend(z['index'].tolist())
        record.append(s['sha256'])
    if rows!=list(range(len(rows))) or len(rows)!=read(BASE/a.split/'PASS.json')['observations']:raise ValueError('Missing source rows')
    atomic_json(a.out/'PASS.json',{'status':'PASS','split':a.split,'rows':len(rows),'names':expected.tolist(),
                'selection':sha(OUT/'selection.json'),'files':record,'outcome_access':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=('TUNE-dev','TUNE-confirmation','TEST','NAVHARD'),required=True)
    p.add_argument('--out',type=Path);p.add_argument('--check',action='store_true');p.add_argument('--rank',type=int)
    a=p.parse_args();a.out=(a.out or CACHE/a.split).resolve();a.out.mkdir(parents=True,exist_ok=True)
    part(a) if a.rank is not None else launch(a)
