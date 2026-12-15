"""Freeze new TRAIN records and predict their base commands using observations alone."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

from pack_labels import atomic_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'cache/local-motion-v1'
PANEL = BASE/'panel.json'
MODEL = BASE/'base-policy.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def key(text):
    return hashlib.sha256(('continuous-motion-v1/'+text).encode()).digest()


def prepare():
    from spatial_vlm_formal import specification
    source = ROOT/'cache/vlm-manifests/TRAIN.json'
    trainer = ROOT/'runs/spatial_vlm-20k-v1'
    seen_file = ROOT/'cache/clean_bank/TRAIN-20k.json'
    used = set(read(seen_file)['tokens'])
    family = read(trainer/'PASS.json')
    if (len(used)!=20000 or family['train_panel']!='TRAIN-20k'
            or family['train_count']!=len(used) or family['epochs']!=8):
        raise ValueError('Expected the frozen 20k projected head')
    rows = read(source)['rows']
    session_roles = {row['source']:row['part'] for row in read(ROOT/'cache/opportunity/pilot-panel.json')['rows']}
    selected = []
    for name, count, expected_sessions in [('fit', 6144, 83), ('val', 768, 11), ('hold', 1280, 20)]:
        pool = [r for r in rows if session_roles[r['session']]==name and r['token'] not in used]
        ordered = sorted(pool, key=lambda r:key(r['token']))
        first = {}
        for row in ordered:
            first.setdefault(row['session'], row['token'])
        mandatory = set(first.values())
        if len(mandatory)!=expected_sessions or len(pool)<count:
            raise ValueError('Insufficient TRAIN source coverage')
        tokens = mandatory | {r['token'] for r in [r for r in ordered if r['token'] not in mandatory][:count-len(mandatory)]}
        selected.extend({'token':r['token'], 'part':name, 'session':r['session']} for r in ordered if r['token'] in tokens)
    if len(selected)!=8192 or len({r['token'] for r in selected})!=8192:
        raise ValueError('Repeated training observation')
    meta = {'scope':'original TRAIN only, all tokens outside the 20k anchor fit; anchor fit had other frames from these sessions',
            'split_source_recordings':{'fit':83,'val':11,'hold':20}, 'rows':selected, 'source_sha256':sha(source), 'excluded_sha256':sha(seen_file)}
    members=[]
    for seed in family['seeds']:
        ckpt=trainer/f'spatial_vlm-projected-s{seed}.pt'
        members.append({'seed':seed, 'epoch':8,'weights':str(ckpt),'sha256':sha(ckpt)})
    spec=specification('projected', members, 'local-motion-spatial-base')
    BASE.mkdir(parents=True,exist_ok=True)
    for path,value in ((PANEL,meta),(MODEL,spec)):
        if path.exists() and read(path)!=value:raise ValueError(f'Different freeze at {path}')
        if not path.exists():atomic_json(path,value)
    print(len(selected),sha(PANEL),sha(MODEL),flush=True)


def predict(rank, world, fixture):
    import torch
    from spatial_vlm_formal import FrozenSpatialPolicy
    from spatial_vlm_full_data import ObservationBank
    from spatial_vlm_head import SpatialFrame
    torch.set_num_threads(1)
    source=ObservationBank(ROOT/'cache/spatial_vlm-full-v1/TRAIN','TRAIN')
    roster=read(PANEL)['rows']
    ids=np.array_split(np.arange(len(roster)),world)[rank]
    if fixture:ids=ids[:2]
    rows=[source.source.position[roster[i]['token']] for i in ids]
    grid,camera=source.read(rows)
    corpus=Path(source.source.prefix_identity['root'])
    prefix=np.load(corpus/'prefix.npy',mmap_mode='r')[rows]
    aux=np.load(corpus/'aux.npy',mmap_mode='r')[rows]
    device=torch.device('cuda:0')
    model=FrozenSpatialPolicy(read(MODEL),device)
    values=[torch.from_numpy(a).to(device) for a in (prefix,grid,camera,aux)]
    actions=[]
    with torch.inference_mode():
        for begin in range(0,len(ids),16):
            p,g,c,state=(a[begin:begin+16] for a in values)
            choice,menu=model.decide(SpatialFrame(p,g,c),state)
            if menu.shape!=(len(choice),64) or not (menu==choice[:,None]).any(1).all():
                raise ValueError('Selected action outside physical 64-member menu')
            actions.extend(choice.cpu().tolist())
    dest=BASE/('fixture' if fixture else 'base')
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/f'rank-{rank:02d}.npz'
    tmp=path.with_suffix('.pending.npz')
    np.savez(tmp,indices=ids,token=[roster[i]['token'] for i in ids],action=np.asarray(actions,dtype=np.int16))
    tmp.replace(path)


def main(a):
    if a.command=='prepare':return prepare()
    if a.rank is not None:return predict(a.rank,a.world,a.fixture)
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    if len(set(devices))!=a.world or len(devices)!=a.world:raise ValueError('Wrong accelerators')
    dest=BASE/('fixture' if a.fixture else 'base')
    dest.mkdir(parents=True,exist_ok=True)
    workers=[]
    for rank,device in enumerate(devices):
        log=(dest/f'rank-{rank:02d}.log').open('a')
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(rank)]
        workers.append((subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':device},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for worker,log in workers:
        codes.append(worker.wait());log.close()
    if any(codes):raise RuntimeError(f'Worker exit codes {codes}')
    roster=read(PANEL)['rows']
    jobs=[np.load(dest/f'rank-{i:02d}.npz',allow_pickle=False) for i in range(a.world)]
    try:
        indices,token,actions=(np.concatenate([f[k] for f in jobs]) for k in ('indices','token','action'))
    finally:
        for f in jobs:f.close()
    if list(token)!=[roster[i]['token'] for i in indices] or (not a.fixture and not np.array_equal(indices,np.arange(len(roster)))):
        raise ValueError('Incorrect source roster')
    receipt={'status':'PASS','policy':sha(MODEL),'panel':sha(PANEL),'rows':len(token),'world':a.world}
    if not a.fixture:
        with np.load(BASE/'fixture/rank-00.npz') as f:
            if not np.array_equal(actions[f['indices']],f['action']):raise ValueError('DSW prediction parity failed')
        receipt['dsw_action_checks']=2
    np.savez(dest/'chosen.npz',indices=indices,action=actions,token=token)
    receipt['sha256']=sha(dest/'chosen.npz');atomic_json(dest/'PASS.json',receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','predict'))
    p.add_argument('--world',type=int,default=1);p.add_argument('--rank',type=int);p.add_argument('--fixture',action='store_true')
    main(p.parse_args())
