"""Encode genuine SimScale observations with the same released ReCogDrive VLM and raw-history prompt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

from pack_labels import atomic_json
from simscale_panel import PANEL,ROOT,observed_and_label
from vlm_prefix import ReCogDrivePrefix,configure_runtime

SMOKE_INDEX=(0,1,2,3,3072*4,3072*4+3,(3072+512)*4,(3072+512)*4+3)
SMOKE=ROOT/'evidence/simscale-vlm-fixture'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def setup(folder):
    configure_runtime(folder/'runtime')
    sys.path.insert(0,str(ROOT/'cache/vlm-deps'))
    import torch
    torch.set_num_threads(1)
    return ReCogDrivePrefix('cuda:0')


def encode(encoder,row):
    image,states,aux,target=observed_and_label(row)
    result=encoder.encode(image,states)
    if not np.array_equal(aux,result['aux']):raise ValueError('Mismatch in current observed ego state')
    return result['prefix'],result['aux'],np.asarray(target,dtype=np.float32)


def smoke(rows):
    SMOKE.mkdir(parents=True,exist_ok=True)
    encoder=setup(SMOKE)
    data=[encode(encoder,rows[i]) for i in SMOKE_INDEX]
    path=SMOKE/'sample.npz'
    np.savez(path,ix=np.array(SMOKE_INDEX),prefix=np.stack([d[0] for d in data]),aux=np.stack([d[1] for d in data]),
             labels=np.stack([d[2] for d in data]),uid=np.asarray([rows[i]['uid'] for i in SMOKE_INDEX]))
    atomic_json(SMOKE/'PASS.json',{'status':'PASS','count':len(data),'sha256':sha(path),'panel_sha256':sha(PANEL)})


def work(args,rows):
    out=args.out/f'rank-{args.rank:02d}'
    out.mkdir(parents=True,exist_ok=True)
    enc=setup(out)
    # Every selected accelerator repeats one DSW image. The eight fixtures cover
    # both teacher packages and the three parent-recording partitions.
    with np.load(SMOKE/'sample.npz') as check:
        j=args.rank%len(check['ix'])
        i=int(check['ix'][j])
        vals=encode(enc,rows[i])
        if any(not np.array_equal(v,check[k][j]) for v,k in zip(vals,('prefix','aux','labels'),strict=True)):
            raise ValueError(f'DSW/target feature mismatch on rank {args.rank}')
    indices=np.arange(args.rank,len(rows),args.world)
    start=time.monotonic()
    for n in range(0,len(indices),64):
        ix=indices[n:n+64]
        path=out/f'block-{n:05d}.npz'
        info=path.with_suffix('.json')
        if info.exists():
            saved=json.loads(info.read_bytes())
            if not np.array_equal(saved['indices'],ix) or saved['file_sha256']!=sha(path):
                raise ValueError('An existing extraction block has a different identity')
            continue
        results=[encode(enc,rows[k]) for k in ix]
        arrays=[np.stack(a) for a in zip(*results)]
        if any(not np.isfinite(a).all() for a in arrays):raise ValueError('Nonfinite SimScale features')
        tmp=path.with_suffix('.pending.npz')
        np.savez(tmp,ix=ix,prefix=arrays[0],aux=arrays[1],labels=arrays[2])
        tmp.replace(path)
        atomic_json(info,{'indices':ix.tolist(),'file_sha256':sha(path)})
        print(args.rank,n+len(ix),len(indices),round(time.monotonic()-start,1),flush=True)
    atomic_json(out/'PASS.json',{'status':'PASS','rank':args.rank,'rows':len(indices),'parity':1,'seconds':time.monotonic()-start})


def full(args,rows):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=16 or len(devices)!=16 or args.world!=32:
        raise ValueError('Require 16 assigned devices and 2 workers on each')
    seal={'panel_sha256':sha(PANEL),'dsw_sha256':sha(SMOKE/'sample.npz'),'world':args.world,
          'sources':{str(p):sha(p) for p in [Path(__file__),ROOT/'src/simscale_panel.py',ROOT/'src/vlm_prefix.py']}}
    path=args.out/'seal.json'
    if path.exists() and json.loads(path.read_bytes())!=seal:raise ValueError('Changed extraction pipeline')
    if not path.exists():atomic_json(path,seal)
    procs=[]
    for rank in range(args.world):
        log=(args.out/f'worker-{rank:02d}.log').open('a')
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker','--out',str(args.out),'--world',str(args.world),'--rank',str(rank)]
        procs.append((subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':devices[rank%16]},stdout=log,stderr=subprocess.STDOUT),log))
    status=[]
    for proc,log in procs:status.append(proc.wait());log.close()
    if any(status):raise RuntimeError(f'SimScale encoder ranks failed: {status}')
    arrays={}
    for key,shape,dtype in [('prefix',(67,1536),'float16'),('aux',(24,),'float32'),('labels',(8,3),'float32')]:
        arrays[key]=np.lib.format.open_memmap(args.out/(key+'.pending.npy'),mode='w+',dtype=dtype,shape=(len(rows),*shape))
    seen=np.zeros(len(rows),dtype=bool)
    for rank in range(args.world):
        for p in sorted((args.out/f'rank-{rank:02d}').glob('block-*.npz')):
            with np.load(p) as z:
                ids=z['ix']
                if seen[ids].any() or np.any(ids%args.world!=rank):raise ValueError('Invalid synthetic coverage')
                seen[ids]=True
                for k,v in arrays.items():v[ids]=z[k]
    if not seen.all():raise ValueError('Missing synthetic observation')
    for k,v in arrays.items():
        v.flush()
        (args.out/(k+'.pending.npy')).replace(args.out/(k+'.npy'))
    for name,key in [('tokens','uid'),('parents','origin'),('sessions','session'),('parts','part'),('teachers','teacher')]:
        np.save(args.out/(name+'.npy'),np.array([r[key] for r in rows]))
    atomic_json(args.out/'PASS.json',{'status':'PASS','observations':len(rows),'parents':len({r['origin']for r in rows}),
                'gate_workers':args.world,'panel_sha256':seal['panel_sha256'],'uid_sha256':sha(args.out/'tokens.npy'),
                'split':'original TRAIN only; metadata binds privileged labels separately from policy-visible inputs'})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('smoke','worker','full'))
    p.add_argument('--out',type=Path,default=ROOT/'cache/simscale-prefix-v1')
    p.add_argument('--world',type=int,default=32)
    p.add_argument('--rank',type=int)
    a=p.parse_args()
    a.out=a.out.resolve()
    a.out.mkdir(parents=True,exist_ok=True)
    rows=json.loads(PANEL.read_bytes())['rows']
    if a.action=='smoke':smoke(rows)
    elif a.action=='worker':work(a,rows)
    else:full(a,rows)
