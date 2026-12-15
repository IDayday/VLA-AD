"""Run the matched three-BC source continuation and exact common policy export."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from bc_g2_teacher_source import BATCH, COUNTS, EXPERT, LR, OUT, PLAN, SEEDS, SHIFT, TASK, digest, raw, read, utc, verify, write
from gtrs_teacher_training import DEVKIT_PYTHON

for folder in ('edge_evening', 'edge_target_explore'):
    sys.path.insert(0, str(TASK/'src'/folder))
from bc_expand import atomic_file, initial, mapper
from train import seeded_head, step

ARMS=('teacher','recorded')
SOURCE_SUM=sum(COUNTS.values())
SIZE=2*SOURCE_SUM
NODE='dlc1y655hnd6ohva'
BUNDLED=OUT/'observations'
SMOKE_IDS=np.concatenate([np.asarray([i,i+1]) for i in np.cumsum((0,*COUNTS.values()))])


def inputs():
    proof=read(PLAN)
    data=OUT/'targets.npz'
    verify(data,proof['teacher_and_recorded_targets'])
    with np.load(data,allow_pickle=False) as arrays:
        targets={k:arrays[k] for k in arrays.files}
    if len(targets['tokens'])!=SIZE or proof['batch']!=BATCH or proof['learning_rate']!=LR:
        raise ValueError('The shared source exposure schedule changed')
    return proof,targets


def fetch(part, ids, targets, observation=None):
    if part in ('TUNE','replay'):
        split='TRAIN' if part=='replay' else 'TUNE'
        if part=='replay':
            ids=targets['replay_indices'][ids]
        obs=observation if observation is not None else mapper(split)
        data=obs.gather(ids)
        return (data['z'].view(torch.uint16).numpy(),data['query'].view(torch.uint16).numpy(),
                np.asarray(raw(split,'aux')[ids]),np.asarray(obs.tokens[ids]))
    if part=='TRAIN-expert':
        home=EXPERT/'features'
        with np.load(home/'state.npz',allow_pickle=False) as state:
            aux,tokens=state['aux'][ids],state['tokens'][ids]
        z,q=[np.load(home/f'{key}.npy',mmap_mode='r',allow_pickle=False)[ids] for key in ('z','query')]
        return z,q,aux,tokens
    source=SHIFT/'captures/fit'
    z,q,aux=[np.load(source/f'{key}.npy',mmap_mode='r',allow_pickle=False)[ids,1] for key in ('z','q','aux')]
    tokens=np.asarray([row['moved']['token'] for row in read(SHIFT/'rosters/fit.json')])[ids]
    return z,q,aux,tokens


def pieces(targets, small):
    start=0
    for part,n in (*COUNTS.items(),('replay',SOURCE_SUM)):
        ids=np.arange(n,dtype=np.int64)
        if small:
            ids=ids[:2]
        if part in ('TUNE','replay'):
            split='TRAIN' if part=='replay' else 'TUNE'
            lock=read(TASK/'runtime/edge-target-explore/bc-expansion/source-frozen.json')
            manifest=lock['tune_plan' if split=='TUNE' else 'train_plan']
            verify(TASK/manifest['path'],manifest['sha256'])
            aux=lock['source_data'][f'{split}_aux']
            verify(TASK/aux['path'],aux['sha256'])
            obs=mapper(split)
            selected=targets['replay_indices'][ids] if part=='replay' else ids
            blocks=obs.coordinates[selected,0]
            groups=(ids[blocks==block] for block in np.unique(blocks))
        else:
            obs=None
            groups=(ids[i:i+256] for i in range(0,len(ids),256))
        for group in groups:
            positions=group+start
            z,q,aux,tokens=fetch(part,group,targets,obs)
            if not np.array_equal(tokens.astype(str),targets['tokens'][positions]) or not np.isfinite(aux).all():
                raise ValueError(f'Mismatched authentic features in {part}')
            yield positions,(z,q,aux)
        start+=n


def bundle():
    began=monotonic()
    BUNDLED.mkdir(parents=True,exist_ok=True)
    marker=BUNDLED/'complete.json'
    signature=digest(PLAN)
    if marker.is_file():
        previous=read(marker)
        if previous['design']!=signature:
            raise ValueError('Existing source feature bundle belongs to a different experiment')
        for key, item in previous['files'].items():
            verify(BUNDLED/f'{key}.npy',item)
        return
    _,targets=inputs()
    paths={k:BUNDLED/f'{k}.partial.npy' for k in ('z','query','aux')}
    shape={'z':(SIZE,132,2048),'query':(SIZE,2048),'aux':(SIZE,24)}
    buffers={k:np.lib.format.open_memmap(paths[k],mode='w+',dtype=np.float32 if k=='aux' else np.uint16,shape=s) for k,s in shape.items()}
    visited=np.full(SIZE,False)
    for positions,parts in pieces(targets,False):
        if visited[positions].any():
            raise ValueError('Unexpected duplicate source features')
        for store,values in zip(buffers.values(),parts,strict=True):
            store[positions]=values
        visited[positions]=True
    if not visited.all():
        raise ValueError('Incomplete source data materialization')
    for array in buffers.values():
        array.flush()
    del buffers
    receipts={}
    for key,path in paths.items():
        name=BUNDLED/f'{key}.npy'
        path.replace(name)
        receipts[key]=digest(name)
    write(marker,{'design':signature,'files':receipts,'rows':SIZE,'seconds':monotonic()-began})
    print('All matched original/offset source features materialized', flush=True)


def real_device(formal):
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name(0)!='PPU-ZW810E':
        raise ValueError('One physical PPU per continuation lane')
    if formal and not socket.gethostname().startswith(NODE+'-'):
        raise ValueError('The formal matched continuation is signed to the A node')
    torch.set_num_threads(2)
    return torch.device('cuda:0')


def to_device(z,q,aux,device):
    return dict(z=torch.from_numpy(z).view(torch.bfloat16).to(device),
                query=torch.from_numpy(q).view(torch.bfloat16).to(device),
                aux=torch.from_numpy(aux).to(device))


def load_resident(device):
    z=torch.empty((SIZE,132,2048),dtype=torch.bfloat16,device=device)
    q=torch.empty((SIZE,2048),dtype=torch.bfloat16,device=device)
    aux=torch.empty((SIZE,24),dtype=torch.float32,device=device)
    mapped=[np.load(BUNDLED/f'{k}.npy',mmap_mode='r',allow_pickle=False) for k in ('z','query','aux')]
    for lo in range(0,SIZE,256):
        sel=slice(lo,lo+256)
        z[sel].copy_(torch.from_numpy(np.array(mapped[0][sel])).view(torch.bfloat16))
        q[sel].copy_(torch.from_numpy(np.array(mapped[1][sel])).view(torch.bfloat16))
        aux[sel].copy_(torch.from_numpy(np.array(mapped[2][sel])))
    torch.cuda.synchronize()
    return dict(z=z,query=q,aux=aux)


def train(arm, seed, smoke):
    device=real_device(not smoke)
    proof,targets=inputs()
    folder=OUT/('smoke' if smoke else 'trained')/arm/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    checkpoint=folder/'weights.pt'
    done=folder/'complete.json'
    identity={'arm':arm,'seed':seed,'design':digest(PLAN),'smoke':smoke,'program':digest(Path(__file__)),
              'observations':None if smoke else digest(BUNDLED/'complete.json')}
    if done.is_file():
        existing=read(done)
        if existing['identity']!=identity:
            raise ValueError('Continuation output belongs to a different configured lane')
        verify(checkpoint,existing['weights'])
        return
    model,optimizer=initial(seed,device,{'seed_initial':proof['same_seed_optimizer_proof']})
    began=monotonic()
    if smoke:
        parts=list(pieces(targets,True))
        picked=np.concatenate([positions for positions,_ in parts])
        order=np.argsort(picked)
        if not np.array_equal(picked[order],SMOKE_IDS):
            raise ValueError('Smoke lost one of the four actual source inputs')
        picked=picked[order]
        batch=to_device(*(np.concatenate([values[i] for _,values in parts])[order] for i in range(3)),device)
        batch['gt']=torch.from_numpy(targets[arm][picked]).to(device)
        history=[step('bc',model,batch,optimizer,device)]
    else:
        package=read(BUNDLED/'complete.json')
        if (package['design'],package['rows'])!=(identity['design'],SIZE):
            raise ValueError('Unaccepted source feature bundle')
        resident=load_resident(device)
        labels=torch.from_numpy(targets[arm]).to(device)
        picked=np.random.default_rng(np.random.SeedSequence([seed,271856])).permutation(SIZE)
        order=torch.from_numpy(picked).to(device)
        history=[]
        for lo in range(0,SIZE,BATCH):
            idx=order[lo:lo+BATCH]
            batch={k:array[idx] for k,array in resident.items()}
            batch['gt']=labels[idx]
            history.append(step('bc',model,batch,optimizer,device))
    if len(history)!=(1 if smoke else proof['paired_updates']) or min(x[1] for x in history)<=0:
        raise ValueError('Unmatched or ineffective training updates')
    atomic_file(checkpoint,lambda stream:torch.save(model.state_dict(),stream))
    write(done,{'identity':identity,'weights':digest(checkpoint),'order':digest_indices(picked),
                'source_rows':len(picked),'updates':len(history),'loss':float(np.mean([x[0] for x in history])),
                'grad_norm':float(np.mean([x[1] for x in history])),'seconds':monotonic()-began,
                'peak_bytes':torch.cuda.max_memory_allocated(device),
                'actual_tokens':targets['tokens'][picked].tolist() if smoke else None})
    print(arm,seed,len(picked),len(history),flush=True)


def digest_indices(ids):
    from hashlib import sha256
    return sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()


@torch.inference_mode()
def target(arm,seed):
    device=real_device(True)
    data=OUT/'trained'/arm/str(seed)
    model=seeded_head('bc',seed,device).eval().requires_grad_(False)
    receipt=read(data/'complete.json')
    verify(data/'weights.pt',receipt['weights'])
    model.load_state_dict(torch.load(data/'weights.pt',map_location='cpu',weights_only=True),strict=True)
    features=mapper('TEST')
    aux=raw('TEST','aux')
    predicted=np.empty((len(aux),8,3),np.float32)
    done=np.full(len(aux),False)
    for block in np.unique(features.coordinates[:,0]):
        rows=np.flatnonzero(features.coordinates[:,0]==block)
        for lo in range(0,len(rows),96):
            ids=rows[lo:lo+96]
            obs=features.gather(ids)
            predicted[ids]=model(obs['z'].to(device),obs['query'].to(device),torch.from_numpy(aux[ids]).to(device)).cpu().numpy()
            done[ids]=True
    if not done.all() or len(aux)!=12146 or not np.isfinite(predicted).all():
        raise ValueError('Incomplete actual NAVTEST direct reference forecasts')
    file=data/'NAVTEST.npy'
    atomic_file(file,lambda stream:np.save(stream,predicted,allow_pickle=False))
    write(file.with_suffix('.json'),{'weights':receipt['weights'],'predictions':digest(file),
          'observations':features.plan_sha,'rows':len(aux)})


def launch():
    cards=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if not socket.gethostname().startswith(NODE+'-') or len(set(cards))!=16 or torch.cuda.device_count()!=16:
        raise ValueError('Formal matched continuation requires the exact allowed 16-card node')
    bundle()
    lanes=[(arm,seed) for arm in ARMS for seed in SEEDS]
    def run(item):
        card,(arm,seed)=item
        folder=OUT/'trained'/arm/str(seed)
        folder.mkdir(exist_ok=True,parents=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=card,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
        with (folder/'formal.log').open('a') as log:
            for action in ('train','target'):
                subprocess.run([DEVKIT_PYTHON,'-Bu',__file__,action,'--arm',arm,'--seed',str(seed)],
                               cwd=TASK,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        return f'{arm}/{seed}',{name:digest(folder/name) for name in ('complete.json','NAVTEST.json')}
    with ThreadPoolExecutor(len(lanes)) as workers:
        result=dict(workers.map(run,zip(cards[:len(lanes)],lanes,strict=True)))
    for seed in SEEDS:
        teacher,recorded=(read(OUT/'trained'/arm/str(seed)/'complete.json') for arm in ARMS)
        for field in ('updates','source_rows','order'):
            if teacher[field]!=recorded[field]:
                raise ValueError(f'Matched source-exposure parity failed: {seed} {field}')
    write(OUT/'trained/complete.json',{'six_paired_lanes':result,'physical_allocation':16,'finished_utc':utc()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('train','target','launch'))
    parser.add_argument('--arm',choices=ARMS)
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.action=='launch':
        launch()
    elif args.action=='train':
        train(args.arm,args.seed,args.smoke)
    else:
        target(args.arm,args.seed)
