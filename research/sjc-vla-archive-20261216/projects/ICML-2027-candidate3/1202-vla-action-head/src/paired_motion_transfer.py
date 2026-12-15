"""A held-out reference planner and a second set of physical endpoints for the same TRAIN recordings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from pack_labels import atomic_json
from residual_motion import controls,deform
from residual_panel import BASE,PANEL,ROOT,read,sha

DEST=BASE/'independent-baseline'
SPEC=ROOT/'configs/simscale-policy-control.json'
WORDS=ROOT/'cache/clean_bank/BANK.npz'


def alternate_controls():
    u=controls()
    return u+np.sin(np.pi*u)/12


def reference_spec():
    matches=[s for s in read(SPEC)['fixed_policies'] if s['name']=='independent-dictionary']
    if len(matches)!=1 or matches[0]['kind']!='clean':raise ValueError('Unregistered alternate planner')
    return matches[0]


def predict(a):
    import torch
    from deploy_policy import FrozenPolicy
    from panel_inference import Observations
    torch.set_num_threads(1)
    roster=read(PANEL)['rows']
    ix=np.array([i for i,r in enumerate(roster) if r['part'] in ('val','hold')])
    if len(ix)!=2048:raise ValueError('Expected all validation and held-out rows')
    ix=np.array_split(ix,a.world)[a.rank]
    if a.fixture:ix=ix[:2]
    tokens=[roster[i]['token'] for i in ix]
    pattern=reference_spec()
    model=FrozenPolicy(pattern,'cuda:0')
    source=Observations('front','TRAIN')
    ids=source.predict(model,tokens,16)
    if tuple(model.commands.shape)!=(1024,8,3):raise ValueError('The alternate reference changed')
    with np.load(WORDS) as bank:
        if not np.array_equal(model.commands.cpu().numpy(),bank['poses']):raise ValueError('Independent action definitions differ')
    folder=DEST/('fixture' if a.fixture else 'base');folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f'rank-{a.rank:02d}.npz';tmp=dest.with_suffix('.pending.npz')
    np.savez(tmp,indices=ix,token=np.array(tokens),action=ids);tmp.replace(dest)


def predict_all(a):
    folder=DEST/('fixture' if a.fixture else 'base');folder.mkdir(parents=True,exist_ok=True)
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    if len(devices)!=a.world or len(set(devices))!=len(devices):raise ValueError('Wrong assigned GPUs')
    jobs=[]
    for i,device in enumerate(devices):
        log=(folder/f'rank-{i:02d}.log').open('a')
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(i)]
        jobs.append((subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':device},stdout=log,stderr=subprocess.STDOUT),log))
    outputs=[]
    for job,log in jobs:
        outputs.append(job.wait());log.close()
    if any(outputs):raise RuntimeError(f'Failed alternate reference ranks {outputs}')
    bins=[np.load(folder/f'rank-{rank:02d}.npz') for rank in range(a.world)]
    try:ix,tokens,ids=(np.concatenate([z[k] for z in bins]) for k in ['indices','token','action'])
    finally:
        for z in bins:z.close()
    roster=read(PANEL)['rows']
    if len(set(ix.tolist()))!=len(ix) or list(tokens)!=[roster[i]['token'] for i in ix]:raise ValueError('Token identity mismatch')
    if not a.fixture:
        if len(ix)!=2048:raise ValueError('Incomplete alternate population')
        with np.load(DEST/'fixture/chosen.npz') as z:
            if not np.array_equal(z['action'],ids[:len(z['action'])]):raise ValueError('Alternate DSW parity failed')
    path=folder/'chosen.npz'
    np.savez(path,indices=ix,token=tokens,action=ids)
    atomic_json(folder/'PASS.json',{'status':'PASS','rows':len(ix),'selection':sha(SPEC),'bank':sha(WORDS),
           'source':sha(PANEL),'sha256':sha(path),'world':a.world,'interval_s':.5})


def native_init(version):
    import residual_native as runner
    from clean_bank import score
    runner.V=version
    runner.U=alternate_controls()
    with np.load(WORDS) as z:runner.WORDS=z['poses']
    score.initialize(version,'TRAIN',.5, DEST/('runtime-'+version))


def score_grid(a):
    import residual_native as runner
    from clean_bank import score
    import clean_bank_score as native
    path=DEST/('fixture' if a.fixture else 'base')
    sr=read(path/'PASS.json')
    if sr['sha256']!=sha(path/'chosen.npz') or sr['bank']!=sha(WORDS):raise ValueError('Alternate decisions changed')
    with np.load(path/'chosen.npz') as z:ix,tokens,ids=(z[k] for k in ['indices','token','action'])
    full,_,_=score.population('TRAIN',a.version)
    runner.CASES={str(t):full[str(t)] for t in tokens}
    jobs=list(zip(ix.tolist(),tokens.tolist(),ids.tolist(),strict=True))
    chunks=[jobs[i:i+16] for i in range(0,len(jobs),16)]
    folder=DEST/('native-fixture' if a.fixture else 'native')/a.version;folder.mkdir(parents=True,exist_ok=True)
    seal={'decisions':sr['sha256'],'scoring':sha(Path(runner.__file__)),'implementation':sha(Path(__file__)),
          'raw_bank':sha(WORDS),'grid':alternate_controls().tolist(),'interval_s':.5,'version':a.version}
    if (folder/'seal.json').exists() and read(folder/'seal.json')!=seal:raise ValueError('Different inputs/implementation')
    if not (folder/'seal.json').exists():atomic_json(folder/'seal.json',seal)
    todo=[]
    for j,c in enumerate(chunks):
        p=folder/f'block-{j:04d}.npz'
        if p.with_suffix('.json').exists():
            r=read(p.with_suffix('.json'))
            if sha(p)!=r['hash'] or not c or r['tokens']!=[x[1] for x in c]:raise ValueError('Stale native transfer block')
        else:todo.append((j,c))
    if todo:
        with ProcessPoolExecutor(max_workers=min(a.workers,len(todo)),mp_context=mp.get_context('fork'),initializer=native_init,
                                 initargs=(a.version,)) as executor:
            for (j,c),(metrics,err) in zip(todo,executor.map(runner.measure,[c for _,c in todo]),strict=True):
                p=folder/f'block-{j:04d}.npz';tmp=p.with_suffix('.pending.npz')
                np.savez_compressed(tmp,metrics=metrics);tmp.replace(p)
                atomic_json(p.with_suffix('.json'),{'hash':sha(p),'error':err,'tokens':[x[1] for x in c]})
    fields=score.V1_FIELDS if a.version=='v1.1' else native.V2_FIELDS
    parts=[]
    for j in range(len(chunks)):
        with np.load(folder/f'block-{j:04d}.npz') as z:parts.append(z['metrics'])
    metrics=np.concatenate(parts)
    if metrics.shape!=(len(ix),169,len(fields)):raise ValueError('Incomplete alternate labels')
    dest=folder/'labels.npz';tmp=dest.with_suffix('.pending.npz')
    np.savez_compressed(tmp,indices=ix,token=tokens,action=ids,fields=np.array(fields),metrics=metrics,controls=alternate_controls());tmp.replace(dest)
    atomic_json(folder/'PASS.json',{'status':'PASS','rows':len(ix),'interval_s':.5,'sha256':sha(dest),
                'maximum_singleton_error':max(read(folder/f'block-{j:04d}.json')['error'] for j in range(len(chunks)))})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('predict','score'));p.add_argument('--fixture',action='store_true')
    p.add_argument('--world',type=int,default=1);p.add_argument('--rank',type=int);p.add_argument('--version',choices=('v1.1','v2.2'))
    p.add_argument('--workers',type=int,default=40);a=p.parse_args()
    if a.phase=='score':score_grid(a)
    elif a.rank is None:predict_all(a)
    else:predict(a)
