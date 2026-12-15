"""Export the actually deployed 64-action shortlist, VLA features, and the unchanged baseline on that shortlist."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import numpy as np
import torch
from torch.nn import functional as F

from pack_labels import atomic_json
from policy_credit_panel import BASE,PANEL
from residual_panel import ROOT,read,sha
from spatial_vlm_formal import FrozenSpatialPolicy
from spatial_vlm_full_data import ObservationBank
from spatial_vlm_head import SpatialFrame


def memberships(split):
    if split=='TRAIN':return [r['token'] for r in read(PANEL)['rows']]
    if split=='TUNE-dev':return read(ROOT/'evidence/native/tune-panels/dev.json')['tokens']
    if split=='TUNE-confirmation':return read(ROOT/'evidence/native/tune-panels/confirmation.json')['tokens']
    return [r['token'] for r in read(ROOT/f'cache/vlm-manifests/{split}.json')['rows']]


@torch.inference_mode()
def encode(model,frame,state):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        contexts=[head.scene(frame,state) for head in model.heads]
        priorities=[h.coarse_value(c,.025) for h,(_,_,c) in zip(model.heads,contexts,strict=True)]
        coarse_priority=torch.stack(priorities).mean(0)
        ids=model.heads[0].shortlist(coarse_priority,state,64)
        prior=torch.stack([F.log_softmax(c[:,:,0].float(),-1) for _,_,c in contexts]).mean(0).gather(1,ids)
        desc=[];values=[];factor=[];base=[]
        for head,(slots,summary,coarse) in zip(model.heads,contexts,strict=True):
            def save(_layer,args):
                desc.append(args[0].to(torch.float16))
            handle=head.fine[-1].register_forward_pre_hook(save)
            try:learned=head.fine_scores(slots,summary,state,ids).float().sigmoid()
            finally:handle.remove()
            cheap=coarse[:,:,1:].float().sigmoid().mean(-1).gather(1,ids)
            factor.append(learned)
            values.append(.75*learned[:,:,8:].mean(-1)+.25*cheap)
            base.append(cheap)
        score=torch.stack(values).mean(0)+.025*prior
        intrinsic=torch.stack(factor).mean(0)
        feature=torch.cat([*desc,intrinsic.to(torch.float16),prior[:,:,None].half(),
                           torch.stack(base).mean(0)[:,:,None].half()],-1)
        chosen=ids.gather(1,score.argmax(-1,keepdim=True))[:,0]
    if feature.shape[1:]!=(64,588):raise ValueError(f'Unexpected action representation shape {feature.shape}')
    return ids,score,feature,chosen


def rank_work(a):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    split=a.split.split('-')[0]
    tokens=memberships(a.split);i=np.array_split(np.arange(len(tokens)),a.world)[a.rank]
    if a.fixture:i=i[:16]
    subset=[tokens[j] for j in i]
    store=ObservationBank(ROOT/'cache/spatial_vlm-full-v1'/split,split)
    take=[store.source.position[t] for t in subset]
    grid,camera=store.read(take)
    source=ROOT/'cache/corpus-v1'/split
    prefix=np.load(source/'prefix.npy',mmap_mode='r')[take];aux=np.load(source/'aux.npy',mmap_mode='r')[take]
    device=torch.device('cuda:0')
    pref,gr,ca,ax=[torch.as_tensor(v,device=device) for v in (prefix,grid,camera,aux)]
    model=FrozenSpatialPolicy(read(PANEL)['model'],device)
    target=a.out/f'rank-{a.rank:02d}';target.mkdir(parents=True,exist_ok=True)
    identity={'split':a.split,'panel':sha(PANEL),'rank':a.rank,'world':a.world,'indices':i.tolist(),'code':sha(Path(__file__))}
    if (target/'PASS.json').is_file():
        if read(target/'PASS.json')['identity']!=identity:raise ValueError('Different shortlist signature')
        return
    feat=np.lib.format.open_memmap(target/'features.pending.npy',mode='w+',dtype=np.float16,shape=(len(subset),64,588))
    selections=[];values=[];actions=[]
    for off in range(0,len(i),16):
        sl=slice(off,off+16);frame=SpatialFrame(pref[sl],gr[sl],ca[sl])
        ids,score,hidden,chosen=encode(model,frame,ax[sl])
        if off==0:
            standard,menu=model.decide(frame,ax[sl])
            if not torch.equal(ids,menu) or not torch.equal(chosen,standard):
                raise ValueError('New action feature hook changed frozen planner semantics')
        feat[sl]=hidden.cpu().numpy();selections.extend(ids.cpu().tolist());values.extend(score.cpu().tolist())
        actions.extend(chosen.cpu().tolist())
    feat.flush();del feat
    (target/'features.pending.npy').replace(target/'features.npy')
    np.savez(target/'menu.npz',token=subset,indices=i,ids=np.array(selections,dtype=np.int16),base=np.array(values,dtype=np.float32),
             chosen=np.array(actions,dtype=np.int16))
    atomic_json(target/'PASS.json',{'status':'PASS','identity':identity,'rows':len(i),'menu_sha256':sha(target/'menu.npz'),
            'feature_bytes':(target/'features.npy').stat().st_size,'standard_model_replays':min(16,len(i))})


def launcher(a):
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    if len(devices)!=a.world or len(set(devices))!=a.world:raise ValueError('GPU allocation differs from requested ranks')
    a.out.mkdir(parents=True,exist_ok=True);jobs=[]
    for r,dev in enumerate(devices):
        log=(a.out/f'worker-{r:02d}.log').open('a')
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(r)]
        jobs.append((subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':dev},stdout=log,stderr=subprocess.STDOUT),log))
    failed=[]
    for proc,log in jobs:failed.append(proc.wait());log.close()
    if any(failed):raise RuntimeError(f'On-policy feature extraction failed {failed}')
    items=[]
    for r in range(a.world):
        folder=a.out/f'rank-{r:02d}';rc=read(folder/'PASS.json')
        if rc['status']!='PASS' or sha(folder/'menu.npz')!=rc['menu_sha256']:raise ValueError('Unverified shortlist file')
        with np.load(folder/'menu.npz') as z:items.append({k:z[k] for k in z.files})
    merged={k:np.concatenate([x[k] for x in items]) for k in items[0]}
    tokens=memberships(a.split)
    if list(merged['token'])!=[tokens[i] for i in merged['indices']]:raise ValueError('Wrong causal shortlist coverage')
    if not a.fixture and not np.array_equal(merged['indices'],np.arange(len(tokens))):raise ValueError('Incomplete panel')
    if not a.fixture and a.split=='TRAIN':
        with np.load(BASE/'fixture/menu.npz') as old:
            for k in ('ids','chosen','base'):
                np.testing.assert_array_equal(merged[k][old['indices']],old[k])
    np.savez(a.out/'menu.npz',**merged)
    atomic_json(a.out/'PASS.json',{'status':'PASS','panel':a.split,'observations':len(merged['token']),
              'world':a.world,'split_spec':sha(PANEL),'menu_sha256':sha(a.out/'menu.npz'),'contains_outcomes':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=('TRAIN','TUNE-dev','TUNE-confirmation','TEST','NAVHARD'),required=True)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--world',type=int,default=16);p.add_argument('--rank',type=int)
    p.add_argument('--fixture',action='store_true');a=p.parse_args();a.out=a.out.resolve()
    if a.rank is None:launcher(a)
    else:rank_work(a)
