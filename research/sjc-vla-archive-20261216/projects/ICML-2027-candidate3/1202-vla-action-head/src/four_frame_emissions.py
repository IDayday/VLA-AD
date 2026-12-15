"""Compute prior plan menus using only the four raw snapshots advertised by each driving request."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

from credit_inertia import DEV,metadata,observation,shift
from credit_inertia_formal_data import frame_window,population
from credit_inertia_history import EGO_FIELDS
from pack_labels import atomic_json
from policy_credit_features import encode as menu_features
from policy_credit_panel import PANEL
from residual_panel import ROOT,read,sha
from spatial_synthetic_features import layout_from_image,project_grid
from spatial_vlm import observed_camera
from spatial_vlm_formal import FrozenSpatialPolicy
from spatial_vlm_head import SpatialFrame
from vlm_prefix import ReCogDrivePrefix,configure_runtime

BASE=ROOT/'cache/four-frame-v1'
MODES=('reconstruct','snapshot')


def rows(split):
    if split=='TUNE-dev':
        source=metadata(split);return [source[t] for t in read(DEV)['tokens']]
    return population(split)


def physical_history(frames,snapshot):
    from pyquaternion import Quaternion
    history=[{k:f[k] for k in EGO_FIELDS} for f in frames]
    if snapshot:return [history[-1]]*4
    if len(history)==1:
        f=history[0];q=Quaternion(*f['ego2global_rotation'])
        vel=q.rotation_matrix@np.r_[f['ego_dynamic_state'][:2],0.]
        xy=np.asarray(f['ego2global_translation'])
        return [{**f,'ego2global_translation':(xy-(3-j)*.5*vel).tolist()} for j in range(4)]
    while len(history)<4:
        a,b=history[:2];qa,qb=Quaternion(*a['ego2global_rotation']),Quaternion(*b['ego2global_rotation'])
        old={**a,'ego2global_translation':(2*np.asarray(a['ego2global_translation'])-np.asarray(b['ego2global_translation'])).tolist(),
             'ego2global_rotation':(qa*qb.inverse*qa).elements.tolist()}
        history.insert(0,old)
    return history


@torch.inference_mode()
def emission(vlm,actor,image,camera,states):
    capture=[]
    def save(_m,_inputs,x):
        raw=x.last_hidden_state
        capture.append(project_grid(raw,layout_from_image(image,len(raw))))
    hook=vlm.model.vision_model.register_forward_hook(save)
    try:data=vlm.encode(image,states)
    finally:hook.remove()
    if len(capture)!=1:raise ValueError('Expected one VLA visual pass')
    p,g,cam,ego=[torch.as_tensor(v[None],device='cuda:0') for v in (data['prefix'],capture[0],camera,data['aux'])]
    ids,score,_,selected=menu_features(actor,SpatialFrame(p,g,cam),ego)
    return ids[0].cpu().numpy().astype(np.int16),score[0].cpu().numpy(),int(selected[0])


def work(a,entries):
    sys.path.insert(0,str(ROOT/'cache/vlm-deps'));torch.set_num_threads(1)
    configure_runtime(a.out/f'runtime-{a.rank:02d}')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    subset=np.array_split(np.arange(len(entries)),a.world)[a.rank]
    if a.fixture:subset=subset[:4]
    target=a.out/f'rank-{a.rank:02d}.npz';proof=target.with_suffix('.json')
    ident={'split':a.split,'world':a.world,'rank':a.rank,'subset':subset.tolist(),'fixture':a.fixture,'code':sha(Path(__file__)),
           'registered':sha(ROOT/'notes/strict-four-frame-replay.md'),'actor':sha(PANEL)}
    if proof.is_file():
        old=read(proof)
        if ident!=old['identity'] or old['sha256']!=sha(target):raise ValueError('Incompatible inferred menu file')
        return
    vlm=ReCogDrivePrefix();actor=FrozenSpatialPolicy(read(PANEL)['model'],'cuda:0')
    N=len(subset);ids=np.full((N,2,4,64),-1,dtype=np.int16);scores=np.zeros((N,2,4,64),dtype=np.float32)
    best=np.full((N,2,4),-1,np.int16);valid=np.zeros((N,4),bool);clocks=np.zeros((N,4),np.int64)
    hist=[];memo={};replayed=0
    for j,idx in enumerate(subset):
        row=entries[idx];fi,seq=frame_window(row)
        hist.append([f['token'] for f in seq]);ticks=[observation(x,row['session']) for x in seq]
        clocks[j]=[t.clock_us for t in ticks]
        for h in range(4):
            frame=seq[h];cam=frame.get('cams',{}).get('CAM_F0')
            if not cam or not cam.get('data_path') or not (Path(row['sensor_root'])/cam['data_path']).is_file():
                if h==3:raise ValueError('Missing current camera')
                continue
            image,cal=observed_camera({**row,'frame_index':fi-3+h,'token':frame['token']})
            valid[j,h]=True
            for k,name in enumerate(MODES):
                signature=(str(image),name,tuple(f['token'] for f in seq[:h+1]) if k==0 else (frame['token'],))
                # Cached values represent identical raw inference inputs. Force a duplicate recomputation on the fixture.
                if signature not in memo or a.fixture:
                    vals=emission(vlm,actor,image,cal,physical_history(seq[:h+1],k==1))
                    if signature in memo:
                        for x,y in zip(vals,memo[signature],strict=True):np.testing.assert_array_equal(x,y)
                        replayed+=1
                    memo[signature]=vals
                ids[j,k,h],scores[j,k,h],best[j,k,h]=memo[signature]
        if j and j%32==0:print(a.rank,j,N,flush=True)
    lower=np.hstack([np.zeros((N,1),bool),((np.diff(clocks,axis=1)>0)&(np.diff(clocks,axis=1)<=550000))])
    tmp=target.with_suffix('.pending.npz');np.savez_compressed(tmp,index=subset,token=[entries[i]['token'] for i in subset],history=hist,
                    ids=ids,score=scores,action=best,valid=valid,adjacent=lower,clock=clocks);tmp.replace(target)
    atomic_json(proof,{'status':'PASS','identity':ident,'sha256':sha(target),'requests':N,'mechanical_duplicate_replays':replayed})


def launch(a,entries):
    ds=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    if len(ds)!=a.world or len(set(ds))!=a.world:raise ValueError('Wrong physical node binding')
    jobs=[]
    for r,d in enumerate(ds):
        log=(a.out/f'worker-{r:02d}.log').open('a')
        jobs.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(r)],
                           env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for job,log in jobs:codes.append(job.wait());log.close()
    if any(codes):raise RuntimeError(f'Missing causal emissions {codes}')
    parts=[]
    for r in range(a.world):
        f=a.out/f'rank-{r:02d}.npz';s=read(f.with_suffix('.json'))
        if sha(f)!=s['sha256']:raise ValueError('Changed emission')
        with np.load(f) as z:parts.append({k:z[k] for k in z.files})
    data={k:np.concatenate([piece[k] for piece in parts]) for k in parts[0]};ix=data['index']
    if not np.array_equal(ix,np.arange(len(ix))) or (not a.fixture and len(entries)!=len(ix)):raise ValueError('Incomplete raw observations')
    if a.fixture and not sum(read((a.out/f'rank-{r:02d}.json'))['mechanical_duplicate_replays'] for r in range(a.world)):
        raise ValueError('Fixture lacks an identical frame seen in two requests')
    if not a.fixture and a.split=='TUNE-dev':
        with np.load(BASE/'fixture/emissions.npz') as orig:
            for k in ('ids','score','action','valid','history'):np.testing.assert_array_equal(data[k][orig['index']],orig[k])
    path=a.out/'emissions.npz';np.savez_compressed(path,**data)
    atomic_json(a.out/'PASS.json',{'status':'PASS','scope':a.split,'rows':len(ix),'world':a.world,'precision':'BF16 single-row action inference',
                               'digest':sha(path),'published_outcome_access':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',dest='split',choices=('TUNE-dev','TUNE-confirmation','TEST','NAVHARD'),required=True)
    p.add_argument('--fixture',action='store_true');p.add_argument('--world',type=int,default=16);p.add_argument('--rank',type=int);p.add_argument('--out',type=Path)
    a=p.parse_args();a.out=(a.out or BASE/('fixture' if a.fixture else a.split)).resolve();a.out.mkdir(parents=True,exist_ok=True);entries=rows(a.split)
    launch(a,entries) if a.rank is None else work(a,entries)
