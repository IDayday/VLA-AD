"""Measure the native values of frozen student trajectories and fit action-matched critics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from data import ROOT as PILOT_ROOT, SEEDS, TASK, observations, read, sha, write
from train import load_model
from model import encode

ROOT=TASK/'runtime/edge-own-support'
CONTRACT=TASK/'research/edge-own-support.md'
PANEL=TASK/'runtime/edge-priority-panel'
BONES=('release','sft-g2')
COPIES=[(b,s) for b in BONES for s in SEEDS]
ARMS=('soft-teacher','native-teacher','nearest-teacher','native-student','native-soft-mix','native-order-soft-values')
EXTRA=('soft-student','soft-teacher-replayed')
READOUTS=('original',*ARMS)


def path(role,bone,seed):return ROOT/role/bone/f'winner-{seed}'

def tokens_for(role,small=False):return read(PANEL/f'{role}.json')[:8 if small else None]

def verify_grid(bone,seed):
    grid=PILOT_ROOT/'pilot-grid';folder=grid/bone/f'winner-{seed}'
    selection=read(PILOT_ROOT/'pilot-evaluation/selection.json')
    if selection['nominated'][bone]!='winner' or selection['grid_sha256']!=sha(grid/'complete.json'):
        raise ValueError('The fixed generator is not the registered DESIGN winner')
    model,receipt=load_model(folder)
    if receipt['weights_sha256']!=read(grid/'complete.json')['weights'][f'{bone}/winner-{seed}']:
        raise ValueError('The selected pilot generator changed')
    return model,receipt


@torch.inference_mode()
def capture(role,bone,seed,smoke=False):
    base=path('smoke' if smoke else role,bone,seed)
    if role=='confirm' and not smoke:
        proof=read(ROOT/'design/freeze.json')
        if proof['contract']!=sha(CONTRACT):raise ValueError('Missing fixed B nomination')
    if (base/'complete.json').is_file():
        r=read(base/'complete.json')
        if r['actions_sha256']!=sha(base/'actions.npz') or r['latent_sha256']!=sha(base/'latent.npy'):raise ValueError('Changed captured actions')
        return
    ts=tokens_for(role,smoke);base.parent.mkdir(parents=True,exist_ok=True)
    model,receipt=verify_grid(bone,seed);device='cuda' if smoke else 'cpu';model.to(device)
    x=observations(bone,role,ts,device);traces=[]
    hook=model.value.register_forward_pre_hook(lambda layer,args:traces.append(args[0].detach().float().cpu().numpy().copy()))
    plans=[]; logits=[]
    try:
        for i in range(0,len(ts),32):
            pred,val=model(*(x[k][i:i+32] for k in ('z','query','aux')))
            plans.append(pred.cpu().numpy());logits.append(val.cpu().numpy())
    finally: hook.remove()
    latent=np.concatenate(traces);actions=np.concatenate(plans);values=np.concatenate(logits)
    if (latent.shape!=(len(ts),64,224) or actions.shape!=(len(ts),64,8,3) or not np.isfinite(actions).all()
        or not np.isfinite(latent).all() or not np.isfinite(values).all()):raise ValueError('Invalid frozen generator surface')
    with TemporaryDirectory(dir=base.parent,prefix='.capture-') as tmp:
        stage=Path(tmp)/'frozen';stage.mkdir();np.savez(stage/'actions.npz',tokens=np.asarray(ts),poses=actions)
        np.save(stage/'latent.npy',latent);np.save(stage/'original-logits.npy',values)
        write(stage/'complete.json',{'rows':len(ts),'role':role,'bone':bone,'seed':seed,'weights_sha256':receipt['weights_sha256'],
              'actions_sha256':sha(stage/'actions.npz'),'latent_sha256':sha(stage/'latent.npy'),'logits_sha256':sha(stage/'original-logits.npy'),
              'device':device,'smoke':smoke,'contract':sha(CONTRACT)})
        stage.rename(base)


def capture_all(role):
    cores=min(4,max(1,len(os.sched_getaffinity(0))//4))
    def one(bs):
        env=dict(os.environ,OPENBLAS_NUM_THREADS=str(cores),MKL_NUM_THREADS=str(cores),OMP_NUM_THREADS=str(cores))
        subprocess.run([sys.executable,'-B',__file__,'capture','--role',role,'--bone',bs[0],'--seed',str(bs[1]),'--threads',str(cores)],env=env,check=True)
    with ThreadPoolExecutor(4) as workers:list(workers.map(one,COPIES))
    root=ROOT/role;write(root/'captures.json',{'role':role,'sha':{f'{b}-{s}':sha(path(role,b,s)/'complete.json') for b,s in COPIES}})


def menu_names():return [f'{b}.{s}.{j}' for b,s in COPIES for j in range(64)]


def menu():
    base=ROOT/'fit';ids=menu_names();ts=np.asarray(tokens_for('fit'));plans=[];proof=read(base/'captures.json')
    for b,s in COPIES:
        folder=path('fit',b,s);r=read(folder/'complete.json')
        if proof['sha'][f'{b}-{s}']!=sha(folder/'complete.json') or sha(folder/'actions.npz')!=r['actions_sha256']:raise ValueError('FIT actions changed')
        with np.load(folder/'actions.npz') as z:
            if not np.array_equal(z['tokens'],ts):raise ValueError('Different FIT rosters')
            plans.append(z['poses'])
    file=base/'native-commands.npz';np.savez(file,tokens=ts,candidate_ids=np.tile(ids,(len(ts),1)),poses=np.concatenate(plans,1))
    write(base/'menu.json',{'sha256':sha(file),'native_actions_per_protocol':len(ts)*len(ids),'capture_sha256':sha(base/'captures.json')})


def native(file,dest,protocol,workers):
    if (dest/'complete.json').exists():
        if read(dest/'complete.json')['input_sha256']!=sha(file):raise ValueError('Existing native scores used a different menu')
        return
    with TemporaryDirectory(dir=dest.parent,prefix='.sim-') as tmp:
        folder=Path(tmp)/'scored';env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,'-B',str(TASK/'src/score_candidates.py'),'--split','TRAIN','--protocol',protocol,'--input',str(file),'--output',str(folder),
                        '--workers',str(workers),'--batch-size','64','--verify-per-scene','1'],env=env,check=True)
        folder.rename(dest)


def reorder_soft(native_scores,soft_scores):
    # Average tied ranks inside each scene; every strict native ordering is retained.
    order=np.argsort(native_scores,axis=1,kind='stable'); value=np.take_along_axis(native_scores,order,axis=1)
    ranks=np.sort(soft_scores,axis=1); result=np.empty_like(ranks)
    for row in range(len(order)):
        boundaries=np.r_[0,np.flatnonzero(np.diff(value[row])!=0)+1,value.shape[1]]
        means=np.add.reduceat(ranks[row],boundaries[:-1],dtype=np.float64)/np.diff(boundaries)
        result[row,order[row]]=np.repeat(means,np.diff(boundaries))
    return result


def training_labels(bone,seed,role='fit',smoke=False):
    folder=path('smoke' if smoke else role,bone,seed);ts=tokens_for(role,smoke)
    original=PILOT_ROOT/'fit-labels/supervision.npz'; binding=read(PILOT_ROOT/'fit-labels/labels.json')
    if sha(original)!=binding['labels_sha256']:raise ValueError('Teacher supervision changed')
    with np.load(original) as z:
        all_tokens=z['tokens'].tolist();lookup={t:i for i,t in enumerate(all_tokens)};ids=[lookup[t] for t in ts]
        tposes,soft,tval=z['proposals'][ids],z['teacher_value'][ids],z['native_value'][ids]
    with np.load(folder/'actions.npz') as z:
        if not np.array_equal(z['tokens'],ts):raise ValueError('Student vs source fit identity')
        poses=z['poses']
    nearest=[]
    for a,b in zip(np.array_split(poses,max(1,len(poses)//64)),np.array_split(tposes,max(1,len(poses)//64)),strict=True):
        u,v=[encode(torch.tensor(w)).double().flatten(-2) for w in (a,b)]
        nearest.append(torch.cdist(u,v).argmin(-1).numpy())
    nearest=np.concatenate(nearest)
    aval=[]
    for version,metric in [('v1','score'),('v2','score_no_ec')]:
        folder2=folder/('native-'+version) if smoke else ROOT/'fit'/('native-'+version)
        r=read(folder2/'complete.json');tokens=np.load(folder2/'tokens.npy').astype(str);names=np.load(folder2/'candidate_ids.npy'); start=0 if smoke else COPIES.index((bone,seed))*64
        want=[f'{bone}.{seed}.{j}' for j in range(64)]
        if (r['files_sha256']['metrics.npy']!=sha(folder2/'metrics.npy') or not np.array_equal(tokens,ts)
            or not np.array_equal(names[:,start:start+64],np.tile(want,(len(ts),1)))):raise ValueError('Actual student slot returns are not aligned')
        aval.append(np.load(folder2/'metrics.npy',mmap_mode='r')[:,start:start+64,r['metric_names'].index(metric)])
    sval=np.stack(aval,-1).astype(np.float32)
    vals={'soft-teacher':soft,'native-teacher':tval,'nearest-teacher':tval[np.arange(len(ts))[:,None],nearest],
          'native-student':sval,'native-soft-mix':.5*(sval+soft),'native-order-soft-values':np.stack([reorder_soft(sval[:,:,k],soft[:,:,k]) for k in (0,1)],-1)}
    out=folder/'training-labels.npz';np.savez(out,tokens=np.asarray(ts),nearest_teacher=nearest,**vals)
    write(folder/'labels.json',{'sha256':sha(out),'rows':len(ts),'source_sha256':binding['labels_sha256'],'methods':list(vals),
          'nearest_differs_fraction':float(np.mean(nearest!=np.arange(64)[None,:])),'native_teacher_vs_student_mae':np.abs(tval-sval).mean((0,1)).tolist(),
          'native_nearest_vs_student_mae':np.abs(vals['nearest-teacher']-sval).mean((0,1)).tolist()})


def train_one(bone,seed,arm,smoke=False):
    base=path('smoke' if smoke else 'fit',bone,seed);r=read(base/'complete.json');file=base/'training-labels.npz';info=read(base/'labels.json')
    if info['sha256']!=sha(file) or r['latent_sha256']!=sha(base/'latent.npy'):raise ValueError('Changed frozen student states or labels')
    dst=base/'critics'/arm;dst.mkdir(parents=True,exist_ok=True);weights=dst/'weights.pt'
    if (dst/'complete.json').exists():
        if read(dst/'complete.json')['weights_sha256']!=sha(weights):raise ValueError('Existing critic changed')
        return
    device='cuda';model,_=verify_grid(bone,seed);head=model.value.to(device).requires_grad_(True);head.train()
    inputs=torch.tensor(np.load(base/'latent.npy'),device=device)
    if arm in EXTRA:
        ext=ROOT/('teacher-on-student' if arm=='soft-student' else 'teacher-on-teacher-replay')/bone/f'winner-{seed}'
        er=read(ext/'complete.json');external=ext/'values.npz';label_sha=sha(external)
        if er['values_sha256']!=label_sha:raise ValueError('Changed external teacher rescore')
        with np.load(external) as z:
            if not np.array_equal(z['tokens'],tokens_for('fit',smoke)):raise ValueError('External score row mismatch')
            target=z['values']
    else:
        with np.load(file) as z:target=z[arm]
        label_sha=info['sha256']
    labels=torch.tensor(target.copy(),dtype=torch.float32,device=device)
    if labels.shape!=(len(inputs),64,2) or not torch.isfinite(labels).all() or labels.min()<0 or labels.max()>1.000001:raise ValueError('Value label range')
    epochs=2 if smoke else 12;bsize=min(len(inputs),64);optimizer=torch.optim.AdamW(head.parameters(),lr=.00032,weight_decay=.015)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs*((len(inputs)+bsize-1)//bsize),eta_min=.000032)
    history=[]
    for e in range(epochs):
        rng=np.random.default_rng(np.random.SeedSequence([seed,e]));order=rng.permutation(len(inputs));total=torch.zeros((),device=device)
        for i in range(0,len(inputs),bsize):
            ix=torch.as_tensor(order[i:i+bsize],device=device); y=labels[ix];logit=head(inputs[ix]); prob=logit.sigmoid()
            loss=.30*F.binary_cross_entropy_with_logits(logit,y)-.15*(F.softmax(y/.08,dim=1)*F.log_softmax(prob/.08,dim=1)).sum(1).mean()
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True);optimizer.step();sched.step();total+=loss.detach()*len(ix)
        history.append(float(total)/len(inputs))
    temp=dst/'.weights.pending';torch.save(head.cpu().state_dict(),temp);temp.replace(weights)
    write(dst/'complete.json',{'arm':arm,'seed':seed,'bone':bone,'epochs':epochs,'rows':len(inputs),'weights_sha256':sha(weights),'generator_sha256':r['weights_sha256'],
          'label_sha256':label_sha,'code_sha256':sha(Path(__file__)),'loss':history,'contract':sha(CONTRACT),'smoke':smoke})


def grid(arms):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');host=socket.gethostname()
    if host not in ('dlch36bkb1sl1c3u-master-0','dlc1y655hnd6ohva-master-0') or os.environ.get('COMPUTE_POOL_NODE')!=host or torch.cuda.device_count()!=16:
        raise ValueError('Full critic matrix requires the designated public GPU worker')
    works=[(b,s,m) for b,s in COPIES for m in arms]; lanes=[works[i::16] for i in range(16)]
    def run(item):
        i,work=item
        for b,s,m in work:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            subprocess.run([sys.executable,'-B',__file__,'train','--bone',b,'--seed',str(s),'--arm',m],env=env,check=True)
    with ThreadPoolExecutor(16) as ws:list(ws.map(run,enumerate(lanes)))
    write(ROOT/'fit'/('critic-grid.json' if tuple(arms)==ARMS else 'external-'+arms[0]+'.json'),{'arms':arms,'weights':{f'{b}/{s}/{m}':sha(path('fit',b,s)/'critics'/m/'weights.pt') for b,s,m in works},'contract':sha(CONTRACT)})


def smoke():
    b,s=COPIES[0];capture('fit',b,s,True);p=path('smoke',b,s)
    with np.load(p/'actions.npz') as z: ts,poses=z['tokens'],z['poses']
    file=p/'native-menu.npz';np.savez(file,tokens=ts,poses=poses,candidate_ids=np.tile([f'{b}.{s}.{j}' for j in range(64)],(len(ts),1)))
    for v in ('v1','v2'):native(file,p/('native-'+v),v,2)
    training_labels(b,s,smoke=True)
    for arm in ARMS:train_one(b,s,arm,True)
    write(ROOT/'engineering.json',{'causal_rows':len(ts),'native_actions':int(np.prod(poses.shape[:2])),'arms':ARMS,'true_receipts':{v:sha(p/('native-'+v)/'complete.json') for v in ('v1','v2')},'value_input':224,'frozen':True})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['smoke','capture','captures','menu','v1','v2','labels','train','grid','external']);p.add_argument('--bone',choices=BONES);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--arm',choices=ARMS+EXTRA);p.add_argument('--role',default='fit',choices=['fit','design','confirm']);p.add_argument('--workers',type=int,default=38);p.add_argument('--threads',type=int,default=2);a=p.parse_args();torch.set_num_threads(a.threads)
    if a.phase=='smoke':smoke()
    elif a.phase=='capture':capture(a.role,a.bone,a.seed)
    elif a.phase=='captures':capture_all(a.role)
    elif a.phase=='menu':menu()
    elif a.phase in ('v1','v2'):native(ROOT/'fit/native-commands.npz',ROOT/'fit'/('native-'+a.phase),a.phase,a.workers)
    elif a.phase=='labels':
        for b,s in COPIES:training_labels(b,s)
        write(ROOT/'fit/labels-complete.json',{'cells':len(COPIES),'receipts':[sha(path('fit',b,s)/'labels.json') for b,s in COPIES]})
    elif a.phase=='train':train_one(a.bone,a.seed,a.arm)
    elif a.phase=='grid':grid(ARMS)
    else:grid((a.arm,))
