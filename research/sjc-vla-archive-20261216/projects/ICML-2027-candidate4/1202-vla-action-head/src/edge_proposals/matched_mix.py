"""Isolate which action received native supervision in a matched half-soft critic."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import subprocess
import sys
import numpy as np
import torch
from torch.nn import functional as F
from own_support import BONES, COPIES, ROOT, SEEDS, TASK, native, path, read, sha, verify_grid, write
from support_eval import cohort, export, summary
from support_factorial import recording_bootstrap

NAME='teacher-native-soft-mix'
CONTRACT=TASK/'research/edge-matched-native-mixture.md'


def fit(bone,seed,control,smoke):
    folder=path('smoke' if smoke else 'fit',bone,seed);src=folder/'training-labels.npz';cap=read(folder/'complete.json')
    if sha(src)!=read(folder/'labels.json')['sha256'] or sha(folder/'latent.npy')!=cap['latent_sha256']:raise ValueError('Changed half-soft source')
    model,_=verify_grid(bone,seed);net=model.value.to('cuda').requires_grad_(True).train();x=torch.tensor(np.load(folder/'latent.npy'),device='cuda')
    with np.load(src) as z:
        target=z['native-soft-mix'] if control else .5*z['native-teacher']+.5*z['soft-teacher']
    y=torch.tensor(target.copy(),dtype=torch.float32,device='cuda');epochs=2 if smoke else 12;bs=min(len(x),64)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00032,weight_decay=.015)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs*((len(x)+bs-1)//bs),eta_min=.000032);losses=[]
    for e in range(epochs):
        order=np.random.default_rng(np.random.SeedSequence([seed,e])).permutation(len(x));total=torch.zeros((),device='cuda')
        for off in range(0,len(x),bs):
            ix=torch.as_tensor(order[off:off+bs],device='cuda');score=y[ix];logits=net(x[ix]);prob=logits.sigmoid()
            loss=.30*F.binary_cross_entropy_with_logits(logits,score)-.15*(F.softmax(score/.08,dim=1)*F.log_softmax(prob/.08,dim=1)).sum(1).mean()
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True);optimizer.step();sched.step();total+=loss.detach()*len(ix)
        losses.append(float(total)/len(x))
    state=net.cpu().state_dict()
    if control:
        earlier=folder/'critics/native-soft-mix';ref=read(earlier/'complete.json');weights=earlier/'weights.pt'
        if ref['weights_sha256']!=sha(weights):raise ValueError('Changed original mixture weights')
        base=torch.load(weights,map_location='cpu',weights_only=True)
        if list(state)!=list(base) or any(not torch.equal(state[k],base[k]) for k in state):raise ArithmeticError('Matched training did not reproduce registered parameter tensors')
        write(folder/'matched-mix-parity.json',{'source':ref['weights_sha256'],'bitwise_tensors':list(state),'max_difference':0,'rows':len(x),'smoke':smoke})
    else:
        out=folder/'critics'/NAME;out.mkdir(parents=True,exist_ok=True);w=out/'weights.pt';temp=out/'.w.pending';torch.save(state,temp);temp.replace(w)
        write(out/'complete.json',{'arm':NAME,'bone':bone,'seed':seed,'generator_sha256':cap['weights_sha256'],'weights_sha256':sha(w),'label_sha256':sha(src),'contract':sha(CONTRACT),'rows':len(x),'epochs':epochs,'loss':losses,'smoke':smoke})


def grid():
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');host=socket.gethostname()
    if host!='dlch36bkb1sl1c3u-master-0' or os.environ.get('COMPUTE_POOL_NODE')!=host or torch.cuda.device_count()!=16 or len(set(devices))!=16:raise ValueError('Expect allocated release-node 16 PPUs')
    work=[(b,s,c) for b,s in COPIES for c in (True,False)]
    def lane(it):
        i,(b,s,c)=it;env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,'-B',__file__,'fit','--bone',b,'--seed',str(s)]+(['--parity'] if c else []),env=env,check=True)
    with ThreadPoolExecutor(8) as threads:list(threads.map(lane,enumerate(work)))
    write(ROOT/'fit/matched-mixture.json',{'contract':sha(CONTRACT),'weights':{f'{b}.{s}':sha(path('fit',b,s)/'critics'/NAME/'weights.pt') for b,s in COPIES},
                                           'parities':{f'{b}.{s}':sha(path('fit',b,s)/'matched-mix-parity.json') for b,s in COPIES}})


def contrast(role):
    summary(role,NAME);base=cohort(role,'main');extra=cohort(role,NAME);res={};seeds=SEEDS
    for v,m in [('v1','score'),('v2','score_no_ec')]:
        data={}
        for folder in (base,extra):
            f=folder/v;r=read(f/'complete.json');ts=np.load(f/'tokens.npy').astype(str);names=np.load(f/'candidate_ids.npy')[0].tolist();vals=100*np.load(f/'metrics.npy')[:,:,r['metric_names'].index(m)]
            if folder==base:ref=ts
            if not np.array_equal(ts,ref):raise ValueError('Mixture comparisons do not cover the same scenes')
            for i,n in enumerate(names):
                if n in data and not np.array_equal(vals[:,i],data[n]):raise ValueError('Common original scorer differs')
                data[n]=vals[:,i]
        stats,_=recording_bootstrap(ts);res[v]={}
        for b in BONES:
            d=np.mean([data[f'{b}.{s}.native-soft-mix']-data[f'{b}.{s}.{NAME}'] for s in seeds],axis=0);res[v][b]=stats(d)
    write(extra/'matched-contrast.json',{'role':role,'own_minus_teacher_native_in_same_soft_mix':res})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['smoke','fit','grid','export','v1','v2','report']);p.add_argument('--role',choices=['design','confirm'],default='design');p.add_argument('--bone',choices=BONES);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--parity',action='store_true');p.add_argument('--workers',type=int,default=32);a=p.parse_args();torch.set_num_threads(1 if a.phase in ('smoke','fit','grid') else 5)
    if a.phase=='smoke':
        for control in (True,False):fit('release',SEEDS[0],control,True)
    elif a.phase=='fit':fit(a.bone,a.seed,a.parity,False)
    elif a.phase=='grid':grid()
    elif a.phase=='export':export(a.role,NAME,False)
    elif a.phase=='report':contrast(a.role)
    else:
        parent=cohort(a.role,NAME);native(parent/'commands.npz',parent/a.phase,a.phase,a.workers)
