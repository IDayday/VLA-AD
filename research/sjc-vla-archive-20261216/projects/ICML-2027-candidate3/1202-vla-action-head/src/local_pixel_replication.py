"""Replicate the locked local-content interaction on 26 new confirmation recordings."""
import argparse
import itertools
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from torch.nn import functional as F
from action_head import HeadConfig
from local_pixel_effect import LocalEvidence,FITS,SEEDS,READS,CONTENTS,MASKS,CONFIG,policy_name
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from spatial_vlm_formal import CELLS,LOOKUP,inputs,read_freeze
from spatial_vlm_full_data import ObservationBank
from spatial_vlm_head import SpatialFrame
from tracking_geometry import load_vocabulary

PANEL=ROOT/'evidence/native/tune-panels/confirmation.json'
PRIOR=ROOT/'runs/spatial_vlm-formal-confirmation-v1'


def generate(a):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    src=ObservationBank(ROOT/'cache/spatial_vlm-full-v1/TUNE','TUNE')
    freeze,reg=read_freeze(CONFIG);rows,_=inputs(src,freeze['populations']['TUNE'],a.rank,16)
    if a.fixture:rows=rows[:16]
    tokens=np.asarray(src.source.tokens)[rows]
    gr,cam=src.read(rows);fo=ROOT/'cache/corpus-v1/TUNE'
    values=[np.load(fo/(k+'.npy'),mmap_mode='r')[rows] for k in ('prefix','aux')]
    p,x,g,c=[torch.as_tensor(m,device='cuda:0') for m in (*values,gr,cam)]
    actual={};by_name={v['name']:v for v in freeze['policies']}
    snapshot=[]
    with torch.inference_mode():
        for fit,seed in itertools.product(FITS,SEEDS):
            label=f'spatial_vlm-{fit}-s{seed}';member=by_name[label]['members'][0];ck=Path(member['weights'])
            if sha(ck)!=member['sha256']:raise ValueError('Changed frozen head')
            saved=torch.load(ck,map_location='cpu',weights_only=True)
            m=LocalEvidence(HeadConfig(**saved['head_config']),CELLS,LOOKUP,'cuda:0',fit)
            m.load_state_dict(saved['model']);m.eval()
            for start in range(0,len(rows),16):
                sl=slice(start,start+16);state=x[sl]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    slots,summary,coarse=m.scene(SpatialFrame(p[sl],g[sl],c[sl]),state)
                    ids=m.shortlist(m.coarse_value(coarse,.025),state,64)
                    prior=F.log_softmax(coarse[:,:,0].float(),-1).gather(1,ids)
                    cheap=coarse[:,:,1:].float().sigmoid().mean(-1).gather(1,ids)
                    for geom,col,mask in itertools.product(READS,CONTENTS,MASKS):
                        m.read_geometry=geom;m.content=col;m.visibility=mask
                        fine=m.fine_scores(slots,summary,state,ids).float().sigmoid()[:,:,8:].mean(-1)
                        final=(.75*fine+.25*cheap+.025*prior).argmax(-1,keepdim=True)
                        actual.setdefault(policy_name(fit,seed,geom,col,mask),[]).extend(ids.gather(1,final)[:,0].cpu().tolist())
            original=PRIOR/f'rank-{a.rank:02d}'/(label+'.npy')
            previous=np.load(original,mmap_mode='r')[:len(rows)]
            np.testing.assert_array_equal(np.asarray(actual[policy_name(fit,seed,fit,'real','original')]),previous)
            snapshot.append(sha(original))
    target=a.out/f'rank-{a.rank:02d}.npz'
    np.savez_compressed(target,token=tokens,**{k:np.asarray(v,np.int16) for k,v in actual.items()})
    atomic_json(target.with_suffix('.json'),{'status':'PASS','sha256':sha(target),'original_shards':snapshot,'freeze':reg,'rows':len(tokens)})


def launch(a):
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    if (not a.fixture and len(devices)!=16) or (a.fixture and len(devices)!=1):raise ValueError('Unexpected device allocation')
    jobs=[]
    for r,d in enumerate(devices):
        log=(a.out/f'worker-{r:02d}.log').open('a')
        jobs.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(r)],
                           env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for j,log in jobs:codes.append(j.wait());log.close()
    if any(codes):raise RuntimeError(f'Local appearance replication failed {codes}')
    bins=[]
    for r in range(len(devices)):
        fp=a.out/f'rank-{r:02d}.npz'
        if read(fp.with_suffix('.json'))['sha256']!=sha(fp):raise ValueError('Unverified forecasts')
        with np.load(fp) as z:bins.append({k:z[k] for k in z.files})
    items={k:np.concatenate([b[k] for b in bins]) for k in bins[0]}
    tok=items.pop('token');lookup={t:i for i,t in enumerate(tok)}
    dest=tok.tolist() if a.fixture else read(PANEL)['tokens']
    if set(dest)!=set(tok) or len(tok)!=len(set(dest)):raise ValueError('Wrong confirmation coverage')
    order=[lookup[t] for t in dest];vocab=load_vocabulary();policies=[]
    for name,d in items.items():
        chosen=d[order];p=a.out/(name+'.npz');np.savez_compressed(p,token=dest,action_id=chosen,poses=vocab[chosen])
        if not a.fixture:
            with np.load(ROOT/'runs/local-pixel-confirm-dsw/rank-00.npz') as ref:
                q={t:i for i,t in enumerate(dest)};np.testing.assert_array_equal(ref[name],chosen[[q[t] for t in ref['token']]])
        policies.append({'name':name,'path':str(p),'interval':.1})
    atomic_json(a.out/'policies.json',{'policies':policies})
    atomic_json(a.out/'PASS.json',{'status':'PASS','observations':len(tok),'policies':len(items),'fixture':a.fixture,
                       'calibration':sha(CONFIG),'primary_panel':sha(PANEL),'original_actions_per_unchanged_model':len(tok)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--rank',type=int);p.add_argument('--fixture',action='store_true')
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True);launch(a) if a.rank is None else generate(a)
