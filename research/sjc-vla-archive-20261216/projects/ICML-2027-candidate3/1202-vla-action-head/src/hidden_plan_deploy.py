"""Export a single-vision-pass student's action without accessing any previous image or emitted decision."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from agentinput_credit import INPUT
from credit_inertia_agentinput import prefix_states
from hidden_plan_assess import RUN,OUT
from hidden_plan_train import MODES,SEEDS,Head,STRENGTH
from policy_credit_train import motion_features
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from tracking_geometry import load_vocabulary
from vlm_prefix import observations


@torch.inference_mode()
def work(a):
    dev=torch.device('cuda:0');torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    d=INPUT/a.split/'current'/f'rank-{a.rank:02d}'
    proof=read(d/'PASS.json');r=OUT/'selection.json';choice=read(r)['choices']
    with np.load(d/'menu.npz') as z:tok=z['token'];index=z['indices'];ids=z['ids'];base=z['base'];initial=z['chosen']
    with np.load(d/'observed.npz') as z:
        np.testing.assert_array_equal(z['token'],tok)
        # Only the request's four advertised ego statuses are loaded from this archive.
        aux=np.stack([observations(prefix_states(local))[2] for local in z['local']])
    if sha(d/'menu.npz')!=proof['menu_sha256']:raise ValueError('Unverified current VLA packet')
    ft=torch.as_tensor(np.load(d/'features.npy',mmap_mode='c'),device=dev)
    g=torch.as_tensor(motion_features(),device=dev)[torch.as_tensor(ids.astype(np.int64),device=dev)]
    aux=torch.as_tensor(aux,device=dev)
    out={'base':initial}
    for m in MODES:
        ds=[]
        for seed in SEEDS[:3]:
            ck=RUN/f'{m}-s{seed}'/'head.pt';fitted=read(ck.parent/'PASS.json')
            if sha(ck)!=fitted['weights_sha']:raise ValueError('Changed incoming head')
            net=Head().to(dev).eval();net.load_state_dict(torch.load(ck,weights_only=False,map_location='cpu')['model'])
            curr=[]
            for j in range(0,len(tok),64):
                s=slice(j,j+64)
                with torch.autocast('cuda',dtype=torch.bfloat16):z=net(ft[s],g[s],aux[s])
                curr.append(z.sigmoid().cpu().numpy())
            v=np.concatenate(curr);ds.append(v)
            select=(base+STRENGTH*choice[m]['alpha']*v).argmax(1);out[f'{m}-s{seed}']=ids[np.arange(len(tok)),select]
        k=m+'-ensemble';sel=(base+STRENGTH*choice[k]['alpha']*np.mean(ds,axis=0)).argmax(1);out[k]=ids[np.arange(len(tok)),sel]
    p=a.out/f'rank-{a.rank:02d}.npz';np.savez_compressed(p,token=tok,index=index,**out)
    atomic_json(p.with_suffix('.json'),{'status':'PASS','rows':len(tok),'sha256':sha(p),'native_observations':sha(d/'PASS.json'),'weights':sha(r)})


def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    if a.rank is not None:return work(a)
    cards=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(cards)!=16 or len(set(cards))!=16:raise ValueError('Full 16-card export required')
    jobs=[]
    for r,d in enumerate(cards):
        log=(a.out/f'worker-{r:02d}.log').open('a');jobs.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(r)],
              env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for j,l in jobs:codes.append(j.wait());l.close()
    if any(codes):raise RuntimeError(f'Missing student outputs {codes}')
    data={}
    for r in range(16):
        p=a.out/f'rank-{r:02d}.npz'
        if sha(p)!=read(p.with_suffix('.json'))['sha256']:raise ValueError('Unsealed forecast')
        with np.load(p) as z:
            for k in z.files:data.setdefault(k,[]).append(z[k])
            if r==0 and a.split=='TUNE-dev':
                with np.load(ROOT/'evidence/hidden-plan-deploy-dsw/rank-00.npz') as d:
                    for k in z.files:np.testing.assert_array_equal(z[k],d[k])
    arrays={k:np.concatenate(v) for k,v in data.items()};tok=arrays.pop('token');idx=arrays.pop('index')
    np.testing.assert_array_equal(idx,np.arange(len(tok)))
    with np.load(INPUT/a.split/'current/menu.npz') as z:
        np.testing.assert_array_equal(tok,z['token']);np.testing.assert_array_equal(arrays['base'],z['chosen'])
    vocab=load_vocabulary();spec=[]
    for name,ids in arrays.items():
        p=a.out/('student-'+name+'.npz');np.savez_compressed(p,token=tok,action_id=ids,poses=vocab[ids])
        spec.append({'name':p.stem,'path':str(p),'interval':.1,'sha256':sha(p)})
    atomic_json(a.out/'policies.json',{'policies':spec})
    atomic_json(a.out/'PASS.json',{'status':'PASS','split':a.split,'rows':len(tok),'policies':len(spec),'source':'one current official VLA image and four ego statuses'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',required=True);p.add_argument('--rank',type=int);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();a.out=a.out.resolve();run(a)
