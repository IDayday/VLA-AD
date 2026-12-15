"""Apply a frozen frame-local residual head to observational shortlists and export original commands."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from pack_labels import atomic_json
from policy_credit_panel import BASE
from policy_credit_train import CreditHead, motion_features
from residual_panel import ROOT, read, sha
from tracking_geometry import load_vocabulary


def registration(args):
    if args.fixture:
        directory=ROOT/'runs/policy-credit-dsw/joint-s1202'
        return [{'name':'fixture','seeds':[1202],'checkpoints':[str(directory)],'single_alpha':1.,'ensemble_alpha':1.}]
    source=read(args.registration)
    if source['status']!='PASS':
        raise ValueError('An accepted, validation-frozen protocol is required')
    if 'deployment' in source:
        return source['deployment']
    from policy_credit_assess import RUN, RECIPES, SEEDS
    families=RECIPES if args.split=='TUNE-dev' else dict.fromkeys(('joint','noec','incoming','slot',
            source['controls']['strongest'],source['controls']['strongest-ensemble'].removesuffix('-ensemble')))
    records=[]
    for kind in families:
        records.append({'name':kind,'seeds':list(SEEDS),'checkpoints':[str(RUN/f'{kind}-s{s}') for s in SEEDS],
                        'single_alpha':source['winner'][kind]['alpha'],'ensemble_alpha':source['winner'][kind+'-ensemble']['alpha']})
    return records


def features(args):
    return BASE/('fixture' if args.fixture else args.split)


@torch.inference_mode()
def predict(args,spec):
    folder=features(args)
    ok=read(folder/'PASS.json')
    if ok['contains_outcomes'] or ok['world']!=args.world:raise ValueError('Observational shortlist receipts differ')
    chunk=folder/f'rank-{args.rank:02d}'
    rc=read(chunk/'PASS.json')
    if sha(chunk/'menu.npz')!=rc['menu_sha256']:raise ValueError('Unsealed shortlist')
    with np.load(chunk/'menu.npz') as z:
        ids=z['ids'];tokens=z['token'];ix=z['indices'];base=z['base'];original=z['chosen']
    if not np.array_equal(ids[np.arange(len(ix)),base.argmax(1)],original):raise ValueError('Original policy mismatch')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    raw=np.load(chunk/'features.npy',mmap_mode='c')
    if raw.shape!=(len(ix),64,588):raise ValueError('Malformed learned action representation')
    f=torch.as_tensor(raw,device='cuda:0');motion=torch.as_tensor(motion_features(),device='cuda:0')
    ids_t=torch.as_tensor(ids.astype(np.int64),device='cuda:0')
    out={'base':original};source={}
    for family in spec:
        ds=[]
        for seed,name in zip(family['seeds'],family['checkpoints'],strict=True):
            ck=Path(name)/'head.pt';receipt=read(ck.parent/'PASS.json')
            if receipt['weights_sha']!=sha(ck) or receipt['identity']['seed']!=seed:raise ValueError('Unverified weights')
            net=CreditHead().to('cuda:0').eval()
            weights=torch.load(ck,map_location='cpu',weights_only=False)
            net.load_state_dict(weights['model'],strict=True)
            pieces=[]
            for j in range(0,len(ix),64):
                sl=slice(j,j+64)
                with torch.autocast('cuda',dtype=torch.bfloat16):d,_=net(f[sl],motion[ids_t[sl]])
                pieces.append(d.cpu().numpy())
            delta=np.concatenate(pieces);ds.append(delta)
            choice=(base+family['single_alpha']*delta).argmax(1)
            label=f'{family["name"]}-s{seed}';out[label]=ids[np.arange(len(ix)),choice];source[label]=receipt['weights_sha']
            if args.fixture:
                with np.load(ck.parent/'evaluation.npz') as z:
                    np.testing.assert_array_equal(tokens,z['token'])
                    np.testing.assert_allclose(delta,z['delta'],rtol=0,atol=.0002)
        j=(base+family['ensemble_alpha']*np.stack(ds).mean(0)).argmax(1)
        out[family['name']+'-ensemble']=ids[np.arange(len(ix)),j]
    target=args.out/f'rank-{args.rank:02d}.npz';tmp=target.with_suffix('.pending.npz')
    np.savez_compressed(tmp,token=tokens,index=ix,**out);tmp.replace(target)
    atomic_json(target.with_suffix('.json'),{'status':'PASS','sha256':sha(target),'fit_sources':source,
               'observational_input':sha(chunk/'PASS.json'),'rows':len(ix)})


def merge(args,spec):
    acc={}
    for r in range(args.world):
        part=args.out/f'rank-{r:02d}.npz'
        if sha(part)!=read(part.with_suffix('.json'))['sha256']:raise ValueError('Rank prediction digest changed')
        with np.load(part) as z:
            for k in z.files:acc.setdefault(k,[]).append(z[k])
    full={k:np.concatenate(v) for k,v in acc.items()}
    folders=features(args)
    with np.load(folders/'menu.npz') as z:
        for k,source in [('token','token'),('index','indices'),('base','chosen')]:np.testing.assert_array_equal(full[k],z[source])
        if len(set(full['token']))!=len(full['token']):raise ValueError('Duplicate evaluation input')
    tokens=full.pop('token');full.pop('index')
    vocab=load_vocabulary();policies=[]
    for label,ids in full.items():
        p=args.out/(args.prefix+'-'+label+'.npz');tmp=p.with_suffix('.pending.npz')
        np.savez_compressed(tmp,token=tokens,action_id=ids,poses=vocab[ids].astype(np.float32));tmp.replace(p)
        policies.append({'name':p.stem,'path':str(p),'interval':.1,'sha256':sha(p)})
    atomic_json(args.out/'policies.json',{'policies':policies})
    atomic_json(args.out/'PASS.json',{'status':'PASS','split':args.split,'count':len(tokens),'policies':len(full),
         'selection':None if args.fixture else sha(args.registration),'menu':sha(folders/'PASS.json'),
         'scope':'Current observation only. Every policy exports one original command at 40 x 0.1 s.','families':spec})


def main(args):
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True)
    spec=registration(args)
    if args.rank is not None:return predict(args,spec)
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    if len(set(devices))!=args.world or len(devices)!=args.world:raise ValueError('Physical GPU count mismatch')
    jobs=[]
    for r,d in enumerate(devices):
        log=(args.out/f'worker-{r:02d}.log').open('a')
        jobs.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(r)],
                        env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for proc,log in jobs:codes.append(proc.wait());log.close()
    if any(codes):raise RuntimeError(f'Inference failed {codes}')
    merge(args,spec)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path);p.add_argument('--prefix',default='credit')
    p.add_argument('--split',choices=('TRAIN','TUNE-dev','TUNE-confirmation','TEST','NAVHARD'),required=True)
    p.add_argument('--world',type=int,default=16);p.add_argument('--rank',type=int);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fixture',action='store_true');a=p.parse_args()
    if not a.fixture and not a.registration:p.error('Frozen validation receipt required')
    main(a)
