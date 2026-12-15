"""Test whether reactive traffic changes the best member of a frozen strong G2 menu."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from calibrate import TASK,atomic,capture_path,read,sha,write
sys.path.insert(0,str(TASK/'src'))
import score_policies
from score_navsim import BINDING,load_cohort
from score_pack import read as read_bytes

ROOT=TASK/'runtime/edge-reactive-support';CONTRACT=TASK/'research/edge-reactive-support.md';SEED=271011
NAMES=[f'student-{i:02}' for i in range(64)]

def prepare(smoke):
    src=capture_path('fit',SEED);proof=read(src/'complete.json');a=src/'actions.npz';logits=src/'original-logits.npy'
    if sha(a)!=proof['actions_sha256'] or sha(logits)!=proof['logits_sha256'] or proof['rows']!=5120:raise ValueError('Need the accepted full-generator source commands')
    raw=TASK/'runtime/corpus-raw/TRAIN';record=dict(zip(np.load(raw/'token.npy').astype(str),np.load(raw/'session.npy').astype(str),strict=True))
    with np.load(a) as z:t=z['tokens'].astype(str);p=z['poses']
    sessions=np.asarray([record[x] for x in t]);order=sorted(range(len(t)),key=lambda i:hashlib.sha256(('reactive-support-271051-'+t[i]).encode()).digest());chosen=[];seen=set()
    for i in order:
        if sessions[i] not in seen:chosen.append(i);seen.add(sessions[i])
    if len(chosen)!=85:raise ValueError('Wrong FIT recording membership')
    chosen+=([i for i in order if i not in set(chosen)][:43]);chosen=np.asarray(sorted(chosen,key=lambda i:t[i]));chosen=chosen[:2] if smoke else chosen
    d=ROOT/('smoke' if smoke else 'source');d.mkdir(parents=True,exist_ok=True);s=np.load(logits,mmap_mode='r')[chosen];prob=np.exp(-np.logaddexp(0.,-s.astype(np.float64)));policy=np.argmax(prob.mean(-1),axis=1)
    f=d/'commands.npz';atomic(f,lambda out:np.savez(out,tokens=t[chosen],candidate_ids=np.tile(NAMES,(len(chosen),1)),poses=p[chosen],sessions=sessions[chosen],policy=policy));write(d/'ready.json',{'rows':len(chosen),'groups':len(set(sessions[chosen])),'sha256':sha(f),'weights':proof['weights_sha256'],'source':sha(src/'complete.json'),'contract':sha(CONTRACT)})

def official_job(job):
    token,location,poses,check=job;payload=lzma.decompress(read_bytes(location));out,_,_,_=score_policies.reactive(payload,poses)
    err=0.
    if check:
        first,_,_,_=score_policies.reactive(payload,poses[[63,0]])
        err=float(np.abs(first-out[[63,0]]).max())
        if err>1e-7:raise ArithmeticError(f'Order-dependent reactive return {token}')
    return token,out,err

def score(smoke,shard,workers):
    d=ROOT/('smoke' if smoke else 'source');p=d/'commands.npz';r=read(d/'ready.json')
    if sha(p)!=r['sha256']:raise ValueError('Changed frozen reactive probes')
    world=load_cohort(BINDING.read_bytes(),'TRAIN');outdir=d/f'reactive-{shard}';outdir.mkdir(parents=True,exist_ok=True);score_policies.initialize(outdir,'navhard')
    traffic=type(score_policies.settings[3]).__name__
    if 'IDM' not in traffic:raise ValueError('Expected the released reactive IDM traffic policy')
    with np.load(p) as z:t=z['tokens'].astype(str);poses=z['poses']
    rows=np.arange(len(t)) if smoke else np.array_split(np.arange(len(t)),4)[shard]
    jobs=[(t[i],Path(world[t[i]]['cache_v2']),poses[i],j==0) for j,i in enumerate(rows)]
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('fork')) as proc:obs=list(proc.map(official_job,jobs,chunksize=1))
    ids,values,err=zip(*obs,strict=True);values=np.stack(values);k=score_policies.V2_METRICS.index('score_no_ec')
    if not np.array_equal(ids,t[rows]) or not np.isfinite(values).all() or values.shape!=(len(rows),64,len(score_policies.V2_METRICS)):raise ValueError('Incomplete reactive native returns')
    f=outdir/'returns.npz';atomic(f,lambda st:np.savez(st,tokens=t[rows],values=values[:,:,k]));write(outdir/'complete.json',{'sha256':sha(f),'input':r['sha256'],'rows':len(rows),'traffic':traffic,'reversed_order_error':max(err)})

def log_replay(smoke,workers):
    d=ROOT/('smoke' if smoke else 'source');p=d/'commands.npz';out=d/'logged';
    if (out/'complete.json').exists():return
    with TemporaryDirectory(dir=d,prefix='.log-score-') as tmp:
        stage=Path(tmp)/'reactive-training-ordinary-v2';subprocess.run([sys.executable,'-B',str(TASK/'src/score_candidates.py'),'--protocol','v2','--split','TRAIN','--input',str(p),'--output',str(stage),'--workers',str(workers),'--batch-size','64','--verify-per-scene','1'],env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),check=True);stage.rename(out)

def report(smoke):
    d=ROOT/('smoke' if smoke else 'source');p=d/'commands.npz';pr=read(d/'ready.json');logged=d/'logged';lr=read(logged/'complete.json')
    if lr['input_sha256']!=pr['sha256'] or sha(logged/'metrics.npy')!=lr['files_sha256']['metrics.npy']:raise ValueError('Changed ordinary scores')
    with np.load(p) as z:t=z['tokens'].astype(str);session=z['sessions'].astype(str);current=z['policy']
    if not np.array_equal(t,np.load(logged/'tokens.npy').astype(str)):raise ValueError('Different ordinary scene order')
    log=100*np.load(logged/'metrics.npy')[:,:,lr['metric_names'].index('score_no_ec')];parts=[];ids=[]
    for i in range(1 if smoke else 4):
        file=d/f'reactive-{i}/returns.npz';r=read(file.with_name('complete.json'))
        if r['input']!=pr['sha256'] or r['sha256']!=sha(file):raise ValueError('Different reactive source')
        with np.load(file) as z:parts.append(100*z['values']);ids.extend(z['tokens'].tolist())
    if not np.array_equal(ids,t):raise ValueError('Reactive and logged populations differ')
    react=np.concatenate(parts);oracle=react.max(1);row=np.arange(len(t));tie=log==log.max(1,keepdims=True);best=np.where(tie,react,-np.inf).max(1);gap=oracle-best
    gs,ix,cnt=np.unique(session,return_inverse=True,return_counts=True);draw=np.random.default_rng(271051).integers(len(gs),size=(10000,len(gs)))
    def stat(x):
        sum_=np.bincount(ix,weights=x,minlength=len(gs));return {'mean':float(x.mean()),'ci95':np.quantile(sum_[draw].sum(1)/cnt[draw].sum(1),[.025,.975]).tolist()}
    choices={'deployed':current,'logged_argmax':log.argmax(1),'IDM_argmax':react.argmax(1),'maximin':np.minimum(log,react).argmax(1)}
    write(d/'complete.json',{'scope':'single-stage TRAIN-only reactive IDM; no target benchmark input','smoke':smoke,'rows':len(t),'sessions':len(gs),
        'choices':{k:{'logged':stat(log[row,v]),'IDM':stat(react[row,v])} for k,v in choices.items()},'idm_regret_after_best_logged_tie':stat(gap),'fraction_residual_gt_2pp':float(np.mean(gap>2)),
        'any_joint_over_90':float(np.mean(np.minimum(log,react).max(1)>=90)),'gate':bool(gap.mean()>=.5 and (gap>2).mean()>=.1),'source_sha256':pr['sha256'],'contract':sha(CONTRACT)})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['smoke','prepare','logged','reactive','report']);p.add_argument('--shard',type=int,choices=range(4),default=0);p.add_argument('--workers',type=int,default=32);a=p.parse_args()
    if a.phase=='smoke':prepare(True);log_replay(True,2);score(True,0,2);report(True)
    elif a.phase=='prepare':prepare(False)
    elif a.phase=='logged':log_replay(False,a.workers)
    elif a.phase=='reactive':score(False,a.shard,a.workers)
    else:report(False)
