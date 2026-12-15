"""Replay whole production microbatches on the DSW and verify each of the 16-card retained shards."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from pack_labels import atomic_json
from policy_credit_features import encode
from policy_credit_panel import PANEL as REAL
from residual_panel import read,sha
from spatial_synthetic_panel import BASE,PANEL
from spatial_synthetic_features import setup,visual,SpatialFrame

CHECK=BASE/'production-shape-dsw'


@torch.inference_mode()
def dsw():
    CHECK.mkdir(parents=True,exist_ok=True)
    document=read(PANEL);rows=document['rows'];vision,actor,bank=setup(CHECK)
    ics=[];ids=[];base=[];chosen=[]
    for tier,(lo,hi) in enumerate(document['tier_bounds']):
        starts=[lo]+([9216] if tier==0 else [])
        shards=np.array_split(np.arange(lo,hi),16)
        for j in starts:
            part=next(p for p in shards if j in p)
            off=int(np.flatnonzero(part==j)[0])//16*16
            index=part[off:off+16]
            values=[visual(vision,rows[i],bank,verify=i in (0,9216,12288,12289)) for i in index]
            p,g,c,a,_=[np.stack(group) for group in zip(*values,strict=True)]
            p,g,c,a=[torch.as_tensor(x,device='cuda:0') for x in (p,g,c,a)]
            menu,score,features,action=encode(actor,SpatialFrame(p,g,c),a)
            ics.extend(index);ids.extend(menu.cpu().tolist());base.extend(score.cpu().tolist());chosen.extend(action.tolist())
            print(tier,int(index[0]),len(index),flush=True)
    out=CHECK/'fixture.npz';np.savez(out,index=ics,ids=ids,base=base,chosen=chosen)
    atomic_json(CHECK/'PASS.json',{'status':'PASS','matched_rows':len(ics),'menu':sha(out),'training_outcome_access':False,
                'production_microbatch':16,'panel':sha(PANEL),'code':sha(Path(__file__))})


def merge(a):
    if read(CHECK/'PASS.json')['menu']!=sha(CHECK/'fixture.npz'):raise ValueError('Changed independent reference')
    target=BASE/f'tier-{a.tier:02d}'
    target.mkdir(parents=True,exist_ok=True)
    original=Path(__file__).with_name('spatial_synthetic_features.py')
    source=sha(original)
    if a.launch:
        devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
        if len(devices)!=16 or len(set(devices))!=16:raise ValueError('Require 16 devices')
        children=[]
        for rank,slot in enumerate(devices):
            log=(target/f'parity-rank-{rank:02d}.log').open('a')
            cmd=[sys.executable,'-B','-u',str(original),'--tier',str(a.tier),'--world','16','--out',str(target),'--rank',str(rank)]
            children.append((subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':slot},stdout=log,stderr=subprocess.STDOUT),log))
        codes=[]
        for job,log in children:codes.append(job.wait());log.close()
        if any(codes):raise RuntimeError(f'Failed feature ranks {codes}')
    blocks=[];index=[];ids=[];base=[];choice=[]
    for rank in range(16):
        folder=target/f'rank-{rank:02d}';s=read(folder/'PASS.json')
        if s['identity']['source']!=source or s['identity']['panel']!=sha(PANEL):raise ValueError('Feature provenance changed')
        for k,b in enumerate(s['blocks']):
            path=folder/f'block-{64*k:05d}.npz'
            if sha(path)!=b['sha256']:raise ValueError('Corrupt retained features')
            with np.load(path) as z:
                ix=z['index'];m=z['ids'];v=z['base'];c=z['chosen']
                np.testing.assert_array_equal(m[np.arange(len(ix)),v.argmax(1)],c)
                index.extend(ix);ids.extend(m);base.extend(v);choice.extend(c)
            blocks.append({'path':str(path),'sha256':b['sha256'],'rows':len(ix)})
    ix=np.array(index);m=np.asarray(ids);v=np.asarray(base);c=np.asarray(choice)
    expected=np.arange(*read(PANEL)['tier_bounds'][a.tier]);np.testing.assert_array_equal(ix,expected)
    with np.load(CHECK/'fixture.npz') as z:
        k=np.flatnonzero(np.isin(z['index'],ix));local=z['index'][k]-ix[0]
        if len(k)<16:raise ValueError('Missing production-shape reference')
        np.testing.assert_array_equal(m[local],z['ids'][k]);np.testing.assert_array_equal(c[local],z['chosen'][k])
        err=float(np.abs(v[local]-z['base'][k]).max())
        if err>1e-6:raise ValueError(f'Cross-device scores differ by {err}')
    menu=target/'menus.npz';np.savez(menu,index=ix,ids=m)
    atomic_json(target/'PASS.json',{'status':'PASS','rows':len(ix),'blocks':blocks,'world':16,'tier':a.tier,'menus':sha(menu),
        'model':sha(REAL),'panel':sha(PANEL),'production_parity_rows':len(k),'maximum_base_error':err,'reference':sha(CHECK/'PASS.json')})
    print('accepted',a.tier,len(ix),len(k),err,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dsw',action='store_true');p.add_argument('--tier',type=int,default=0,choices=range(5))
    p.add_argument('--launch',action='store_true');a=p.parse_args()
    dsw() if a.dsw else merge(a)
