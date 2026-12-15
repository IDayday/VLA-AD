"""Bind each full-A generator shard to its actual actions and independent native returns."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from calibrate import TASK,sha,read,write,atomic

ROOT=TASK/'runtime/edge-scale-support';PRIOR=TASK/'runtime/edge-proposal-transfer/full/labels'
CONTRACT=TASK/'research/edge-scaled-support.md';NATIVE={'v1':'score','v2':'score_no_ec'}
NAMES=[f'current-student-slot-{i:02}' for i in range(64)]


def part(i):return ROOT/f'part-{i:02}'


def menu(i):
    d=part(i);c=read(d/'complete.json');file=d/'actions.npz';out=d/'native-menu.npz'
    if sha(file)!=c['actions_sha256']:raise ValueError('Changed captured full generator')
    with np.load(file) as z:
        t=z['tokens'].astype(str);poses=z['poses']
        if poses.shape!=(len(t),64,8,3) or len(set(t))!=len(t):raise ValueError('Invalid full-generator shard')
        atomic(out,lambda f:np.savez(f,tokens=t,poses=poses,candidate_ids=np.tile(NAMES,(len(t),1))))
    write(d/'native-menu.json',{'rows':len(t),'sha256':sha(out),'capture_sha256':sha(d/'complete.json'),'contract':sha(CONTRACT)})


def native(i,v,workers):
    d=part(i);f=d/'native-menu.npz';out=d/('native-'+v);meta=read(d/'native-menu.json')
    if sha(f)!=meta['sha256']:raise ValueError('Changed signed student menu')
    if not (out/'complete.json').is_file():
        with TemporaryDirectory(dir=d,prefix='.score-') as tmp:
            path=Path(tmp)/f'scale-{i:02}-{v}';env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
            subprocess.run([sys.executable,'-B',str(TASK/'src/score_candidates.py'),'--protocol',v,'--split','TRAIN','--input',str(f),'--output',str(path),'--workers',str(workers),'--batch-size','64','--verify-per-scene','1'],env=env,check=True);path.rename(out)
    result=read(out/'complete.json')
    if result['input_sha256']!=meta['sha256'] or result['scenes']!=meta['rows'] or result['candidates_per_scene']!=64:raise ValueError('Incomplete full student score')


def pack():
    original=read(PRIOR/'complete.json');raw=np.load(PRIOR/'tokens.npy').astype(str)
    if len(set(raw))!=72075 or sha(PRIOR/'tokens.npy')!=original['files']['tokens.npy'] or sha(PRIOR/'values.npy')!=original['files']['values.npy']:
        raise ValueError('Incomplete full author binding')
    lookup={t:i for i,t in enumerate(raw)}; seen=np.zeros(len(raw),bool);proofs={}
    with TemporaryDirectory(dir=ROOT,prefix='.packed-') as tmp:
        dst=Path(tmp)/'packed';dst.mkdir();latent=np.lib.format.open_memmap(dst/'latent.npy','w+',np.float32,(len(raw),64,224));ys=np.lib.format.open_memmap(dst/'native-student.npy','w+',np.float32,(len(raw),64,2));ss=np.lib.format.open_memmap(dst/'soft-student.npy','w+',np.float32,(len(raw),64,2))
        for i in range(16):
            d=part(i);c=read(d/'complete.json');tref=read(d/'teacher-complete.json');et=d/'teacher-values.npz'
            if sha(d/'actions.npz')!=c['actions_sha256'] or sha(d/'latent.npy')!=c['latent_sha256'] or sha(et)!=tref['values_sha256']:raise ValueError('Changed scorer or generating surface')
            with np.load(d/'actions.npz') as z, np.load(et) as e:
                tokens=z['tokens'].astype(str);ix=np.asarray([lookup[t] for t in tokens]);values=e['values'];
                if not np.array_equal(e['tokens'].astype(str),tokens) or values.shape!=(len(ix),64,2) or len(set(ix.tolist()))!=len(ix) or seen[ix].any():raise ValueError('Full teacher-on-student order or coverage changed')
                ss[ix]=values;seen[ix]=True
            x=np.load(d/'latent.npy',mmap_mode='r');
            if x.shape!=(len(tokens),64,224) or not np.isfinite(x).all():raise ValueError('Nonfinite student features')
            latent[ix]=x
            signed={}
            for j,(v,m) in enumerate(NATIVE.items()):
                folder=d/('native-'+v);r=read(folder/'complete.json');names=np.load(folder/'candidate_ids.npy');nt=np.load(folder/'tokens.npy').astype(str)
                if not np.array_equal(names,np.tile(NAMES,(len(tokens),1))) or not np.array_equal(nt,tokens) or sha(folder/'metrics.npy')!=r['files_sha256']['metrics.npy'] or r['input_sha256']!=read(d/'native-menu.json')['sha256']:raise ValueError('Different native action labels')
                ys[ix,:,j]=np.load(folder/'metrics.npy',mmap_mode='r')[:,:,r['metric_names'].index(m)];signed[v]=sha(folder/'complete.json')
            proofs[str(i)]={'native':signed,'capture':sha(d/'complete.json'),'soft':sha(d/'teacher-complete.json')}
        if not seen.all() or not np.isfinite(ys).all() or not np.isfinite(ss).all():raise ValueError('Incomplete full fitted source')
        for x in (latent,ys,ss):x.flush()
        del x,latent,ys,ss
        np.save(dst/'tokens.npy',raw);files={p.name:sha(p) for p in dst.glob('*.npy')}
        write(dst/'complete.json',{'status':'FULL_STUDENT_SCORE_SURFACE_VERIFIED','rows':len(raw),'source_shards':proofs,'files':files,
              'teacher_source_sha256':sha(PRIOR/'complete.json'),'contract':sha(CONTRACT)})
        dst.rename(ROOT/'packed')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['menu','v1','v2','pack']);p.add_argument('--part',type=int,choices=range(16));p.add_argument('--workers',type=int,default=38);a=p.parse_args()
    if a.phase=='menu':menu(a.part)
    elif a.phase=='pack':pack()
    else:native(a.part,a.phase,a.workers)
