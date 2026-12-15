"""Export a small prespecified synthetic-training factorial from current standard-API features only."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from pack_labels import atomic_json
from policy_credit_train import CreditHead,motion_features
from residual_panel import ROOT,read,sha
from agentinput_credit import INPUT

NAMES=('joint-synthetic_both','joint-extra_real','noec-synthetic_both','noec-extra_real')
BASE=ROOT/'cache/augmented-memory-v1'


def registration(scale):
    p=ROOT/f'evidence/spatial-synthetic-readouts-{scale}-v1/selection.json'
    return p,{s['name']:s for s in read(p)['deployment'] if s['name'] in NAMES}


@torch.inference_mode()
def work(a):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    reg,arms=registration(a.scale)
    if set(arms)!=set(NAMES):raise ValueError('Missing prespecified trained action heads')
    r=INPUT/a.split/'current'/f'rank-{a.rank:02d}'
    accepted=read(r/'PASS.json')
    if accepted['menu_sha256']!=sha(r/'menu.npz'):raise ValueError('Changed current observation encoding')
    with np.load(r/'menu.npz') as z:ix=z['indices'];tok=z['token'];menu=z['ids'];score=z['base'];original=z['chosen']
    np.testing.assert_array_equal(original,menu[np.arange(len(tok)),score.argmax(1)])
    feat=torch.as_tensor(np.load(r/'features.npy',mmap_mode='c'),device='cuda:0')
    geo=torch.as_tensor(motion_features(),device='cuda:0')[torch.as_tensor(menu.astype(np.int64),device='cuda:0')]
    outputs=[score];direct={}
    for k in NAMES:
        record=arms[k];deltas=[]
        for s,ck in zip(record['seeds'],record['checkpoints'],strict=True):
            p=Path(ck)/'head.pt';proof=read(p.parent/'PASS.json')
            if s!=proof['identity']['seed'] or sha(p)!=proof['weights_sha']:raise ValueError('Synthetic-training model changed')
            net=CreditHead().to('cuda:0').eval()
            net.load_state_dict(torch.load(p,weights_only=False,map_location='cpu')['model'])
            chunks=[]
            for j in range(0,len(tok),64):
                with torch.autocast('cuda',dtype=torch.bfloat16):d,_=net(feat[j:j+64],geo[j:j+64])
                chunks.append(d.cpu().numpy())
            deltas.append(np.concatenate(chunks))
        current=score+record['ensemble_alpha']*np.mean(deltas,axis=0);outputs.append(current)
        direct[k]=record['ensemble_alpha']
    out=a.out/f'rank-{a.rank:02d}.npz'
    np.savez_compressed(out,token=tok,index=ix,ids=menu,name=['base',*NAMES],score=np.stack(outputs))
    atomic_json(out.with_suffix('.json'),{'status':'PASS','rows':len(ix),'digest':sha(out),'registration':sha(reg),
             'observation':sha(r/'PASS.json'),'alphas':direct})


def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    if a.rank is not None:return work(a)
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=16 or len(set(devices))!=16:raise ValueError('Expected full 16-rank inference')
    jobs=[]
    for r,d in enumerate(devices):
        log=(a.out/f'worker-{r:02d}.log').open('a')
        jobs.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(r)],
                         env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for j,log in jobs:codes.append(j.wait());log.close()
    if any(codes):raise RuntimeError(f'Expanded VLA inference failed {codes}')
    arrays={};manifest=[]
    for r in range(16):
        f=a.out/f'rank-{r:02d}.npz';rec=read(f.with_suffix('.json'))
        if sha(f)!=rec['digest']:raise ValueError('Corrupted augmented score shard')
        with np.load(f) as z:
            for k in ('token','index','ids','score'):arrays.setdefault(k,[]).append(z[k])
        if r==0 and a.scale=='small' and a.split=='TUNE-dev':
            with np.load(ROOT/'evidence/augmented-memory-dsw/rank-00.npz') as d,np.load(f) as n:
                for k in ('token','ids','score'):np.testing.assert_array_equal(n[k],d[k])
        manifest.append(rec['digest'])
    output={k:np.concatenate(parts,axis=1 if k=='score' else 0) for k,parts in arrays.items()}
    with np.load(INPUT/a.split/'current/menu.npz') as z:
        np.testing.assert_array_equal(output['token'],z['token']);np.testing.assert_array_equal(output['ids'],z['ids'])
    p=a.out/'scores.npz';np.savez_compressed(p,name=['base',*NAMES],**output)
    atomic_json(a.out/'PASS.json',{'status':'PASS','version':a.scale,'scope':a.split,'names':['base',*NAMES],
              'current':sha(INPUT/a.split/'current/PASS.json'),'registration':sha(registration(a.scale)[0]),'sha256':sha(p),
              'rank_files':manifest,'outcome_input':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scale',required=True,choices=('small','full'));p.add_argument('--split',required=True)
    p.add_argument('--rank',type=int);p.add_argument('--out',type=Path);a=p.parse_args();a.out=(a.out or BASE/a.scale/a.split/'scores').resolve();run(a)
