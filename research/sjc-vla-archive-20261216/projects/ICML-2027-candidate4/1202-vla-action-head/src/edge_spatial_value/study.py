"""Fit and confirm a candidate-conditioned score residual on genuine frozen G2 command surfaces."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch
from model import TrajectoryValue,loss

TASK=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(TASK/'src/edge_full_support'))
from calibrate import atomic,model_from_weights,read,sha,write
ROOT=TASK/'runtime/edge-spatial-value';OWN=TASK/'runtime/edge-own-support';OLD=TASK/'runtime/edge-proposal-transfer';PANEL=TASK/'runtime/edge-priority-panel';CONTRACT=TASK/'research/edge-spatial-value.md'
KINDS=('old','global','spatial');SEEDS=(271011,271012)

def generator(seed):return OLD/'pilot-grid/sft-g2'/f'winner-{seed}'/'weights.pt'

def bundle(role,seed,device,small=False):
    if role=='confirm' and not (ROOT/'design/freeze.json').is_file():raise ValueError('Missing frozen spatial test')
    base=OWN/role/'sft-g2'/f'winner-{seed}';proof=read(base/'complete.json');meta=TASK/'runtime/edge_student'/('confirm-v1' if role=='confirm' else 'priority-pack-v1')/'sft-g2'/role
    weights=generator(seed)
    if proof['weights_sha256']!=sha(weights) or proof['latent_sha256']!=sha(base/'latent.npy') or proof['actions_sha256']!=sha(base/'actions.npz'):raise ValueError('Frozen G2 sample changed')
    tokens=np.asarray(read(PANEL/(role+'.json'))[:8 if small else None]);raw=np.load(meta/'token.npy').astype(str);by_token={t:i for i,t in enumerate(raw)};ix=np.array([by_token[t] for t in tokens]);n=len(tokens)
    with np.load(base/'actions.npz') as z:
        if not np.array_equal(z['tokens'][:n].astype(str),tokens):raise ValueError('Wrong G2 action input order')
        poses=torch.tensor(z['poses'][:n].copy(),device=device)
    x=torch.tensor(np.load(base/'latent.npy',mmap_mode='r')[:n].copy(),device=device)
    z=torch.from_numpy(np.load(meta/'z.npy',mmap_mode='r')[ix]).view(torch.bfloat16).to(device);q=torch.from_numpy(np.load(meta/'query.npy',mmap_mode='r')[ix]).view(torch.bfloat16).to(device)
    targets=None
    if role=='fit':
        ext=OWN/'teacher-on-student/sft-g2'/f'winner-{seed}';wf=ext/'values.npz';nf=base/'training-labels.npz'
        if sha(wf)!=read(ext/'complete.json')['values_sha256'] or sha(nf)!=read(base/'labels.json')['sha256']:raise ValueError('Changed teacher/native actual-action targets')
        with np.load(wf) as w,np.load(nf) as a:
            if not np.array_equal(w['tokens'][:n],tokens) or not np.array_equal(a['tokens'][:n],tokens):raise ValueError('Misaligned same-action supervision')
            targets=torch.tensor(.5*(w['values'][:n]+a['native-student'][:n]),device=device)
    return tokens,x,z,q,poses,targets

def save_dir(kind,seed,small=False):return ROOT/('engineering' if small else 'trained')/f'{kind}-{seed}'

def setup_model(kind,seed,device):
    prior=model_from_weights(generator(seed),read(generator(seed).with_name('complete.json'))['weights_sha256']).value
    torch.manual_seed(seed)
    return TrajectoryValue(kind,prior).to(device)

def fit(kind,seed,small):
    if torch.cuda.device_count()!=1:raise ValueError('A single PPU must be assigned')
    device=torch.device('cuda:0');t,x,z,q,poses,y=bundle('fit',seed,device,small);net=setup_model(kind,seed,device);n=len(t);epochs=2 if small else 12;b=min(n,64)
    if small:
        with torch.no_grad():
            if not torch.equal(net(x,z,q),net.value(x)):raise ArithmeticError('A zero spatial residual must start at the original value head')
    d=save_dir(kind,seed,small);d.mkdir(parents=True,exist_ok=True);f=d/'weights.pt'
    opt=torch.optim.AdamW(net.parameters(),lr=.00032,weight_decay=.015);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((n+b-1)//b),eta_min=.000032);history=[]
    for e in range(epochs):
        ix=np.random.default_rng(np.random.SeedSequence([seed,e])).permutation(n);acc=torch.zeros((),device=device)
        for start in range(0,n,b):
            ids=torch.as_tensor(ix[start:start+b],device=device);val=loss(net(x[ids],z[ids],q[ids]),y[ids]);opt.zero_grad(set_to_none=True);val.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True);opt.step();sched.step();acc+=val.detach()*len(ids)
        history.append(float(acc)/n)
    with torch.inference_mode():
        v=net(x[:4],z[:4],q[:4]).sigmoid().mean(-1).argmax(1);selected=poses[:4][torch.arange(4,device=device),v];assert selected.shape==(4,8,3) and torch.isfinite(selected).all()
    atomic(f,lambda out:torch.save(net.cpu().state_dict(),out));write(d/'complete.json',{'method':kind,'seed':seed,'rows':n,'epochs':epochs,'weights_sha256':sha(f),'frozen_generator_sha256':sha(generator(seed)),'contract':sha(CONTRACT),'smoke':small,'history':history})

def grid():
    host=socket.gethostname();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if host not in ('dlch36bkb1sl1c3u-master-0','dlc1y655hnd6ohva-master-0') or os.environ.get('COMPUTE_POOL_NODE')!=host or torch.cuda.device_count()!=16:raise ValueError('Formal 16 PPU allocation required')
    jobs=[(k,s) for k in KINDS for s in SEEDS]
    def run(pair):
        lane,(k,s)=pair;env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[lane],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');subprocess.run([sys.executable,'-B',__file__,'fit','--kind',k,'--seed',str(s)],env=env,check=True);d=save_dir(k,s);r=read(d/'complete.json');
        if r['rows']!=5120 or r['weights_sha256']!=sha(d/'weights.pt'):raise ValueError('Incomplete spatial ablation')
        return f'{k}-{s}',r['weights_sha256']
    with ThreadPoolExecutor(6) as pool:w=dict(pool.map(run,enumerate(jobs)))
    write(ROOT/'trained/grid.json',{'weights':w,'contract':sha(CONTRACT)})

@torch.inference_mode()
def emit(role):
    frozen=read(ROOT/'trained/grid.json');d=ROOT/role; d.mkdir(parents=True,exist_ok=True);values={}
    for s in SEEDS:
        tokens,x,z,q,poses,_=bundle(role,s,'cpu');
        for k in KINDS:
            key=f'{k}-{s}';f=save_dir(k,s)/'weights.pt'
            if sha(f)!=frozen['weights'][key]:raise ValueError('Model changed before native execution')
            net=setup_model(k,s,'cpu');net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True));net.eval();chunks=[]
            for start in range(0,len(x),32):
                zz,qq,xx,pp=[a[start:start+32] for a in (z,q,x,poses)];idx=net(xx,zz,qq).sigmoid().mean(-1).argmax(1);chunks.append(pp[torch.arange(len(idx)),idx].numpy())
            values[key]=np.concatenate(chunks)
    f=d/'commands.npz';atomic(f,lambda st:np.savez(st,tokens=tokens,candidate_ids=np.tile(list(values),(len(tokens),1)),poses=np.stack(list(values.values()),1)));write(d/'exports.json',{'names':list(values),'sha256':sha(f),'grid':sha(ROOT/'trained/grid.json')})

def native(role,v,workers):
    d=ROOT/role;f=d/'commands.npz';out=d/v
    if sha(f)!=read(d/'exports.json')['sha256']:raise ValueError('Changed spatial candidate commands')
    if (out/'complete.json').is_file():return
    with TemporaryDirectory(dir=d,prefix='.score-') as tmp:
        tgt=Path(tmp)/f'spatial-{role}-{v}';subprocess.run([sys.executable,'-B',str(TASK/'src/score_candidates.py'),'--split','TRAIN','--protocol',v,'--input',str(f),'--output',str(tgt),'--workers',str(workers),'--batch-size','64','--verify-per-scene','1'],env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),check=True);tgt.rename(out)

def report(role):
    d=ROOT/role;raw=TASK/'runtime/corpus-raw/TRAIN';lookup=dict(zip(np.load(raw/'token.npy').astype(str),np.load(raw/'session.npy').astype(str),strict=True));ts=read(PANEL/(role+'.json'));gs,ix,n=np.unique([lookup[t] for t in ts],return_inverse=True,return_counts=True);draw=np.random.default_rng(271045).integers(len(gs),size=(10000,len(gs)));scores={};series={}
    for v,field in [('v1','score'),('v2','score_no_ec')]:
        src=d/v;info=read(src/'complete.json');names=np.load(src/'candidate_ids.npy')[0].tolist();
        if ts!=np.load(src/'tokens.npy').astype(str).tolist() or sha(src/'metrics.npy')!=info['files_sha256']['metrics.npy'] or info['input_sha256']!=read(d/'exports.json')['sha256']:raise ValueError('Wrong spatial native scoring')
        vals=100*np.load(src/'metrics.npy')[:,:,info['metric_names'].index(field)];series[v]={k:np.mean([vals[:,names.index(f'{k}-{s}')] for s in SEEDS],axis=0) for k in KINDS};scores[v]={k:float(x.mean()) for k,x in series[v].items()}
    delta=[series[v]['spatial']-series[v]['global'] for v in ('v1','v2')];joint=np.mean(delta,0);ab=np.bincount(ix,weights=joint,minlength=len(gs));ci=np.quantile(ab[draw].sum(1)/n[draw].sum(1),[.025,.975]);gate=bool(joint.mean()>=.3 and ci[0]>0 and min(float(x.mean()) for x in delta)>=-.2 and sum(s['spatial']-s['old'] for s in scores.values())>0)
    write(d/'summary.json',{'role':role,'scores':scores,'joint_spatial_minus_global':float(joint.mean()),'ci95':ci.tolist(),'gate':gate,'scenes':len(ts),'recordings':len(gs),'contract':sha(CONTRACT)})
    if role=='design':write(d/'freeze.json',{'design':sha(d/'summary.json'),'grid':sha(ROOT/'trained/grid.json')})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['fit','smoke','grid','emit','v1','v2','report']);p.add_argument('--role',choices=['design','confirm'],default='design');p.add_argument('--kind',choices=KINDS);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--workers',type=int,default=32);a=p.parse_args();torch.set_num_threads(1 if a.phase in ('fit','smoke','grid') else 8)
    if a.phase=='smoke':
        for k in KINDS:fit(k,SEEDS[0],True)
        write(ROOT/'engineering/gate.json',{'real_scenes':8,'all_heads_initially_equal':True,'training_updates':2,'contract':sha(CONTRACT)})
    elif a.phase=='fit':fit(a.kind,a.seed,False)
    elif a.phase=='grid':grid()
    elif a.phase=='emit':emit(a.role)
    elif a.phase=='report':report(a.role)
    else:native(a.role,a.phase,a.workers)
