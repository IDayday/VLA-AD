"""Train the shared deployed critic on the complete actual-action supervision surface."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import subprocess
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from calibrate import TASK,OLD,PILOT,atomic,checkpoint,model_from_weights,read,sha,write
from scale_data import ROOT,PRIOR,CONTRACT

SEED=271011
BASE=('soft-T','soft-S','native-S','nativeT-softT','nativeS-softT','nativeS-softS')
AUX=('six-components','true-context','shuffled-context')
DENSE=TASK/'research/edge-action-context-distillation.md'
PACK=ROOT/'packed'
TEACHER_NATIVE=TASK/'runtime/edge-world-teacher/full-native'

def reference(smoke):
    return OLD/'pilot-grid/release/winner-271011/weights.pt' if smoke else checkpoint(SEED,'original')

def standard_data(method,smoke):
    if smoke:
        p=PILOT/'fit/release/winner-271011';q=PILOT/'teacher-on-student/release/winner-271011';n=8
        x=np.load(p/'latent.npy',mmap_mode='r')[:n]
        with np.load(p/'training-labels.npz') as a,np.load(q/'values.npz') as b:
            if not np.array_equal(a['tokens'][:n],b['tokens'][:n]):raise ValueError('Smoke rosters differ')
            soft=a['soft-teacher'][:n];ssoft=b['values'][:n];native=a['native-student'][:n];prior=a['native-teacher'][:n]
        y={'soft-T':soft,'soft-S':ssoft,'native-S':native,'nativeT-softT':.5*(prior+soft),'nativeS-softT':.5*(native+soft),'nativeS-softS':.5*(native+ssoft)}[method]
        return x,y
    meta=read(PACK/'complete.json')
    if meta['contract']!=sha(CONTRACT) or meta['teacher_source_sha256']!=sha(PRIOR/'complete.json'):raise ValueError('Full source binding changed')
    def get(name):
        f=PACK/(name+'.npy')
        if meta['files'][f.name]!=sha(f):raise ValueError(f'Changed packed feature {name}')
        return np.load(f,mmap_mode='r')
    x=get('latent'); soft=np.load(PRIOR/'values.npy',mmap_mode='r')
    if read(PRIOR/'complete.json')['files']['values.npy']!=sha(PRIOR/'values.npy'):raise ValueError('Changed soft teacher targets')
    if method=='soft-T':y=soft
    elif method=='soft-S':y=get('soft-student')
    elif method=='native-S':y=get('native-student')
    elif method=='nativeS-softT':y=.5*(get('native-student')+soft)
    elif method=='nativeT-softT':
        tokens=get('tokens');columns=[]
        for v in ('v1','v2'):
            f=TEACHER_NATIVE/(v+'-returns.npz');rec=read(TEACHER_NATIVE/(v+'-complete.json'))
            if rec['sha256']!=sha(f):raise ValueError('Changed teacher native labels')
            with np.load(f) as z:
                ix=np.searchsorted(z['tokens'],tokens)
                if not np.array_equal(z['tokens'][ix],tokens):raise ValueError('Teacher/student full A rosters disagree')
                columns.append(z['values'][ix])
        y=.5*(np.stack(columns,-1)+soft)
    else:y=.5*(get('native-student')+get('soft-student'))
    return x,y


def train(method,smoke=False):
    if torch.cuda.device_count()!=1:raise ValueError('Need one allowed PPU per active training process')
    file=reference(smoke);digest=sha(file);model=model_from_weights(file,read(file.with_name('complete.json'))['weights_sha256']);head=model.value.requires_grad_(True).to('cuda').train()
    if smoke and method in AUX:
        from scale_context import smoke_inputs
        x,y,dense=smoke_inputs(method)
        file=dense['base'];digest=sha(file);model=model_from_weights(file,digest);head=model.value.requires_grad_(True).to('cuda').train()
    else:
        x,y=standard_data(method,smoke);dense=None
        if method in AUX:
            from scale_context import load_dense
            dense=load_dense()
    x=torch.tensor(np.array(x,copy=True),device='cuda'); y=torch.tensor(np.array(y,copy=True),device='cuda');n=len(x)
    if x.shape!=(n,64,224) or y.shape!=(n,64,2) or not torch.isfinite(y).all():raise ValueError('Invalid aligned scale targets')
    epochs=2 if smoke else 12;batch=min(64,n);torch.manual_seed(SEED);component=nn.Linear(192,6).to('cuda');projection=nn.Linear(192,256).to('cuda')
    params=list(head.parameters())+([*component.parameters(),*projection.parameters()] if method in AUX else [])
    opt=torch.optim.AdamW(params,lr=.00032,weight_decay=.015);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((n+batch-1)//batch),eta_min=.000032)
    receipt=ROOT/('engineering' if smoke else 'trained')/method/'complete.json';receipt.parent.mkdir(parents=True,exist_ok=True);weight=receipt.with_name('weights.pt')
    meta={'seed':SEED,'method':method,'rows':n,'epochs':epochs,'base_sha256':digest,'contract':sha(CONTRACT),'context_contract':sha(DENSE) if method in AUX else None,'smoke':smoke,'program':sha(Path(__file__))}
    if receipt.exists():
        old=read(receipt)
        if old['identity']!=meta or sha(weight)!=old['weights_sha256']:raise ValueError('Changed earlier calibration')
        return
    if dense is not None:
        log=torch.tensor(np.array(dense['logits'],copy=True),device='cuda');mu=torch.tensor(dense['mean'],device='cuda');sd=torch.tensor(dense['std'],device='cuda');
        h=torch.tensor(np.array(dense['feature'],copy=True),device='cuda');hat=torch.tensor(np.array(dense['predictable'],copy=True),device='cuda');donor=torch.tensor(dense['donor'],dtype=torch.long,device='cuda')
    history=[]
    for e in range(epochs):
        perm=np.random.default_rng(np.random.SeedSequence([SEED,e])).permutation(n);total=torch.zeros((),device='cuda')
        for i in range(0,n,batch):
            ix=torch.as_tensor(perm[i:i+batch],device='cuda');hidden=head[:-1](x[ix]);z=head[-1](hidden);t=y[ix]
            loss=.30*F.binary_cross_entropy_with_logits(z,t)-.15*(F.softmax(t/.08,1)*F.log_softmax(z.sigmoid()/.08,1)).sum(1).mean()
            if dense is not None:
                loss=loss+.10*F.binary_cross_entropy_with_logits(component(hidden),log[ix].sigmoid())
                if method!='six-components':
                    target=h[ix] if method=='true-context' else hat[ix]+h[donor[ix]]-hat[donor[ix]]
                    loss=loss+.10*F.mse_loss(projection(hidden),(target-mu)/sd)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True);opt.step();sched.step();total+=len(ix)*loss.detach()
        history.append(float(total)/n)
        print(method,e+1,history[-1],flush=True)
    head.cpu().eval();atomic(weight,lambda f:torch.save(model.state_dict(),f));write(receipt,{'identity':meta,'weights_sha256':sha(weight),'losses':history})


def grid(group):
    host=socket.gethostname();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if host not in ('dlch36bkb1sl1c3u-master-0','dlc1y655hnd6ohva-master-0') or os.environ.get('COMPUTE_POOL_NODE')!=host or torch.cuda.device_count()!=16:raise ValueError('Expected the assigned full-card worker')
    arms=[m for m in BASE if m!='nativeT-softT'] if group=='base' else (['nativeT-softT'] if group=='teacher' else list(AUX))
    def run(item):
        i,m=item;out=ROOT/'trained'/m;out.mkdir(parents=True,exist_ok=True);env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i],OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        with (out/'train.log').open('a') as log:subprocess.run([sys.executable,'-B',__file__,'train','--method',m],check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
        rec=read(out/'complete.json')
        if rec['identity']['rows']!=72075 or rec['weights_sha256']!=sha(out/'weights.pt'):raise ValueError('Incomplete scale critic')
        return m,rec['weights_sha256']
    with ThreadPoolExecutor(len(arms)) as pool:keys=dict(pool.map(run,enumerate(arms)))
    write(ROOT/'trained'/(group+'-complete.json'),{'weights':keys,'group':group,'contract':sha(CONTRACT)})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['smoke','smoke-aux','train','grid']);p.add_argument('--method',choices=BASE+AUX);p.add_argument('--group',choices=['base','teacher','aux']);a=p.parse_args();torch.set_num_threads(1)
    if a.phase.startswith('smoke'):
        group=BASE if a.phase=='smoke' else AUX
        for method in group:train(method,True)
        write(ROOT/'engineering'/(a.phase+'.json'),{'arms':list(group),'true_observations_and_labels':True,'contract':sha(CONTRACT)})
    elif a.phase=='grid':grid(a.group)
    else:train(a.method)
