"""Apply frozen risk models around a reference action family absent from their training."""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from pack_labels import atomic_json
from paired_motion_head import PairedMotionHead
from paired_motion_train import EXPERIMENT as PAIRS,predictions
from paired_motion_transfer import DEST,WORDS,alternate_controls
from residual_motion import deform
from residual_panel import ROOT,PANEL,read,sha


def join(fixture):
    folder=DEST/('fixture' if fixture else 'base')
    with np.load(folder/'chosen.npz') as z:indices,tokens,actions=(z[k] for k in ('indices','token','action'))
    root=DEST/('native-fixture' if fixture else 'native')
    fields=[];arrays=[];sources={}
    for version in ('v1.1','v2.2'):
        location=root/version
        r=read(location/'PASS.json')
        if r['status']!='PASS' or r['rows']!=len(tokens) or r['maximum_singleton_error']>1e-8 or sha(location/'labels.npz')!=r['sha256']:
            raise ValueError('Counterfactual endpoint provenance changed')
        sources[version]=r['sha256']
        with np.load(location/'labels.npz') as z:
            if not np.array_equal(z['indices'],indices) or not np.array_equal(z['action'],actions) or not np.array_equal(z['token'],tokens):
                raise ValueError('Alternate endpoint alignment failed')
            fields.extend([version+'/'+key for key in z['fields']]);arrays.append(z['metrics'])
    truth=np.concatenate(arrays,axis=-1)
    v1=('no_at_fault_collisions','drivable_area_compliance')
    v2=(*v1,'traffic_light_compliance','driving_direction_compliance')
    g=np.stack([(truth[:,:,[fields.index(v+'/'+k) for k in names]]>=1-1e-7).all(-1) for v,names in (('v1.1',v1),('v2.2',v2))],-1)
    roster=read(PANEL)['rows'];cols=[fields.index('v1.1/score'),fields.index('v2.2/score_no_ec')]
    out=DEST/('assessment-fixture' if fixture else 'assessment');out.mkdir(parents=True,exist_ok=True)
    p=out/'supervision.npz';tmp=p.with_suffix('.pending.npz')
    np.savez_compressed(tmp,indices=indices,token=tokens,action=actions,role=[roster[i]['part'] for i in indices],
                  session=[roster[i]['session'] for i in indices],native=truth,gate=g,outcome_columns=cols,fields=fields)
    tmp.replace(p);atomic_json(out/'PASS.json',{'status':'PASS','rows':len(indices),'sources':sources,'sha256':sha(p)})


def feat8(raw):
    if raw.shape[-2:]!=(8,3):raise ValueError('Expected an actual half-second command')
    x,y,h=np.moveaxis(raw,-1,0);t=np.arange(1,9)*.5
    return np.stack([x/(10*t),y/(1+t),np.sin(h),np.cos(h),y/(1+np.abs(x))],-1).astype(np.float32)


@dataclass
class Deployment:
    prefix:torch.Tensor
    aux:torch.Tensor
    actions:torch.Tensor
    look:torch.Tensor
    # Position of the two native total-score heads in the frozen training schema.
    cols:tuple=(6,15)

    def features(self,i):
        return self.prefix[i],self.aux[i],self.actions[self.look[i]]


def infer(a):
    from whole_field import EXPERIMENT as FIELDS
    family=FIELDS if a.whole else PAIRS
    recipe,seed=family[a.rank]
    if a.fixture and a.rank!=0:raise ValueError('DSW fixture uses the registered first checkpoint')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device('cuda:0')
    path=DEST/('fixture' if a.fixture else 'base')
    native=read(path/'PASS.json')
    if sha(path/'chosen.npz')!=native['sha256']:raise ValueError('Alternate reference was altered')
    with np.load(path/'chosen.npz') as z:indices,tokens,ids=(z[k] for k in ('indices','token','action'))
    corpus=ROOT/'cache/corpus-v1/TRAIN'
    lookup={t:i for i,t in enumerate(np.load(corpus/'tokens.npy'))}
    rows=[lookup[t] for t in tokens]
    prefix=np.load(corpus/'prefix.npy',mmap_mode='r')[rows];aux=np.load(corpus/'aux.npy',mmap_mode='r')[rows]
    uniq,look=np.unique(ids,return_inverse=True)
    with np.load(WORDS) as z:words=z['poses']
    features=np.stack([feat8(deform(words[i],alternate_controls())).reshape(169,40) for i in uniq])
    data=Deployment(*(torch.as_tensor(x,device=device) for x in (prefix,aux,features,look)))
    name=f'{recipe}-s{seed}';snap=a.study/name/'head.pt';rc=read(snap.parent/'PASS.json')
    if sha(snap)!=rc['checkpoints']:raise ValueError('Risk head snapshot changed')
    package=torch.load(snap,map_location='cpu',weights_only=True)
    worlds=int(package['identity'].get('worlds',12))
    model=PairedMotionHead(worlds=worlds).to(device)
    model.load_state_dict(package['model']);model.eval()
    vals=predictions(model,data,device,np.arange(len(tokens)))
    if any(x.shape!=(len(tokens),169) or not np.isfinite(x).all() for x in vals.values()):
        raise ValueError('Invalid causal alternate readout')
    folder=a.out/name;folder.mkdir(parents=True,exist_ok=True)
    p=folder/'reference-84.npz';tmp=p.with_suffix('.pending.npz')
    np.savez_compressed(tmp,indices=indices,**vals);tmp.replace(p)
    atomic_json(folder/'PASS.json',{'status':'PASS','weights':sha(snap),'observed':sha(path/'chosen.npz'),
                'forecasts':[{'reference':84,'file':p.name,'sha256':sha(p)}],'rows':len(indices),'uses_native_targets':False})


def launch(a):
    from whole_field import EXPERIMENT as FIELDS
    family=FIELDS if a.whole else PAIRS
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=16 or len(devices)!=16:raise ValueError('Expected the dedicated 16-card job')
    jobs=[]
    for rank,dev in enumerate(devices):
        log=(a.out/f'rank-{rank:02d}.log').open('a')
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(rank)]
        jobs.append((subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':dev},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for job,log in jobs:
        codes.append(job.wait());log.close()
    if any(codes):raise RuntimeError(f'Alternate inference failed {codes}')
    runs={r+f'-s{s}':sha(a.out/(r+f'-s{s}')/'PASS.json') for r,s in family}
    atomic_json(a.out/'PASS.json',{'status':'PASS','runs':runs,'uses_native_targets':False,'whole':a.whole})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('join','predict'));p.add_argument('--fixture',action='store_true')
    p.add_argument('--study',type=Path);p.add_argument('--out',type=Path);p.add_argument('--rank',type=int);p.add_argument('--whole',action='store_true')
    a=p.parse_args()
    if a.phase=='join':join(a.fixture)
    else:
        a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
        if a.rank is None:launch(a)
        else:infer(a)
