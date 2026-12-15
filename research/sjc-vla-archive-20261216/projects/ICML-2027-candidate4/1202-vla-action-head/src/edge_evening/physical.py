"""A proposal-level joint acceleration and curvature decoder on frozen G2 action tokens."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from menu import TASK,encode,decode,sha
from advantage import read,store
from dense import PACK,SCALE
from feasible import SOURCE,verified_npy

ROOT=TASK/"runtime/edge-physical-proposals"
REG=TASK/"research/edge-physical-proposals.md"
ARMS=("signed-original","forward-original","signed-teacher","forward-teacher")
SEEDS=(271141,271142,271143,271144)
LABEL=TASK/"runtime/edge-proposal-transfer/full/labels"

def wrap(x):
    return torch.atan2(x.sin(),x.cos())

def inverse_controls(p,aux,forward):
    b,k=p.shape[:2];zero=p.new_zeros(b,k,1,3);prev=torch.cat((zero,p[:,:,:-1]),2)
    dh=wrap(p[...,2]-prev[...,2])
    middle=prev[...,2]+dh*.5
    chord=(p[...,0]-prev[...,0])*middle.cos()+(p[...,1]-prev[...,1])*middle.sin()
    speed=aux[:,16,None].clamp(0,35).expand(b,k);lo=0 if forward else -6.
    prior=(-2*aux[:,8]/(aux[:,16].clamp(0,35)+1)).clamp(-.18,.18)[:,None,None]
    times=torch.arange(1,9,device=p.device,dtype=p.dtype)
    curve_bias=prior*torch.exp(-times[None,None,:]/2)
    acc=[];arc=[]
    for t in range(8):
        desired=(4*chord[...,t]-speed).clamp(lo,38.)
        change=(desired-speed).clamp(-2.97,2.97)
        end=speed+change;arc.append(.25*(speed+end));acc.append(change*2);speed=end
    arc=torch.stack(arc,-1);acc=torch.stack(acc,-1)
    denom=torch.where(arc.abs()>1e-5,arc,torch.ones_like(arc))
    curve=torch.where(arc.abs()>1e-5,dh/denom,curve_bias)
    return torch.stack(((acc/6).clamp(-.99,.99).atanh(),((curve-curve_bias)/.26).clamp(-.99,.99).atanh()),-1)

def integrate(u,aux,forward):
    v=aux[:,16,None,None].clamp(0,35)
    prior=(-2*aux[:,8]/(aux[:,16].clamp(0,35)+1)).clamp(-.18,.18)[:,None,None]
    t=torch.arange(1,9,device=u.device,dtype=u.dtype)[None,None,:]
    end=(v+3*u[...,0].tanh().cumsum(-1)).clamp(0 if forward else -6,38)
    start=torch.cat((v.expand(-1,end.shape[1],1),end[:,:,:-1]),-1)
    s=.25*(start+end);curv=.26*u[...,1].tanh()+prior*torch.exp(-t/2)
    delta=(curv*s).clamp(-.8,.8);yaw=delta.cumsum(-1);mid=yaw-.5*delta
    return torch.stack(((s*mid.cos()).cumsum(-1),(s*mid.sin()).cumsum(-1),wrap(yaw)),-1)

class Physical(nn.Module):
    def __init__(self,forward):
        super().__init__();self.forward_only=forward
        self.motion=nn.Sequential(nn.LayerNorm(224),nn.Linear(224,128),nn.GELU(),nn.Linear(128,16))
        nn.init.zeros_(self.motion[-1].weight);nn.init.zeros_(self.motion[-1].bias)

    def forward(self,x,aux,nominal=None):
        if nominal is None:nominal=inverse_controls(decode(x[...,192:].reshape(*x.shape[:2],8,4)),aux,self.forward_only)
        correction=1.5*self.motion(x).reshape(*x.shape[:2],8,2).tanh()
        return integrate(nominal+correction,aux,self.forward_only)

def torch_values(path,n):
    return torch.from_numpy(np.array(np.load(path,mmap_mode="r")[:n],copy=True)).cuda()

def fit(arm,seed,small):
    if torch.cuda.device_count()!=1:raise ValueError("Use one bound real PPU per fit")
    n=8 if small else 72075
    torch.set_num_threads(1);torch.manual_seed(seed)
    signed=read(PACK/"complete.json");pr=read(LABEL/"complete.json");src=read(SOURCE/"complete.json")
    t=np.load(PACK/"tokens.npy",mmap_mode="r")[:n].astype(str)
    if not np.array_equal(t,np.load(LABEL/"tokens.npy",mmap_mode="r")[:n].astype(str)):raise ValueError("Physical targets and student slots differ")
    x=torch_values(PACK/"latent.npy",n);teacher=torch_values(LABEL/"poses.npy",n);top=torch_values(LABEL/"selected.npy",n).long()
    aux=torch.from_numpy(np.array(verified_npy(SOURCE,src,"fit-aux.npy")[:n],copy=True)).cuda()
    forward=arm.startswith("forward");net=Physical(forward).cuda().train()
    # Store the analytic start once. All compared fits see the same physical source menu.
    nom=torch.empty((n,64,8,2),dtype=torch.float32,device="cuda")
    for start in range(0,n,256):
        sl=slice(start,start+256);act=decode(x[sl,:,192:].reshape(len(x[sl]),64,8,4));nom[sl]=inverse_controls(act,aux[sl],forward)
    goal="teacher" if arm.endswith("teacher") else "original"
    bs=4 if small else 96;ep=2 if small else 7
    opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.012);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,ep*((n+bs-1)//bs),eta_min=.000035)
    hist=[]
    for e in range(ep):
        perm=np.random.default_rng(np.random.SeedSequence([seed,e])).permutation(n);total=0.
        for j in range(0,n,bs):
            ix=torch.as_tensor(perm[j:j+bs],device="cuda");y0=teacher[ix] if goal=="teacher" else decode(x[ix,:,192:].reshape(len(ix),64,8,4))
            xy=net(x[ix],aux[ix],nom[ix]);scale=xy.new_tensor([3.,1.5])
            err=F.smooth_l1_loss(xy[...,:2]/scale,y0[...,:2]/scale,reduction="none",beta=.4).mean((-2,-1))+1.5*(1-(xy[...,2]-y0[...,2]).cos()).mean(-1)
            loss=.65*err.gather(1,top[ix]).mean()+.35*err.mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step();sch.step();total+=float(loss.detach())*len(ix)
        hist.append(total/n)
    out=ROOT/("smoke" if small else "trained");out.mkdir(exist_ok=True,parents=True);p=out/f"{arm}-{seed}.pt";tmp=p.with_suffix(".pending");torch.save(net.cpu().state_dict(),tmp);tmp.replace(p)
    store(p.with_suffix(".json"),dict(arm=arm,seed=seed,rows=n,epochs=ep,weights_sha256=sha(p),goal=goal,forward_only=forward,training_losses=hist,
          source_input=sha(PACK/"complete.json"),teacher_target=sha(LABEL/"complete.json"),registered=sha(REG)))

def smoke():
    # Invert a truly reachable forward trajectory; quantify reconstruction inside the open non-saturated region.
    a=torch.zeros(3,24);a[:,16]=torch.tensor([2.,4.,7.])
    u=torch.linspace(-.1,.12,3*4*8*2).reshape(3,4,8,2);p=integrate(u,a,True)
    dif=float((integrate(inverse_controls(p,a,True),a,True)-p).abs().max())
    if dif>1e-4:raise ValueError(f"Control integration inversion error {dif}")
    a[:,16]+=4;interior=integrate(u,a,True)
    interior_error=float((integrate(inverse_controls(interior,a,True),a,True)-interior).abs().max())
    if interior_error>1e-4:raise ValueError("A reachable moving trajectory changed")
    fit("forward-teacher",SEEDS[0],True);store(ROOT/"smoke/complete.json",dict(reachable_with_stop_max_component_error=dif,reachable_interior_error=interior_error,data_rows=8))

def grid():
    from socket import gethostname
    gpus=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(set(gpus))!=16 or not os.environ.get("COMPUTE_POOL_TASK") or gethostname() not in ("dlch36bkb1sl1c3u-master-0","dlc1y655hnd6ohva-master-0"):raise ValueError("Wrong 16-card node")
    work=[(a,s) for a in ARMS for s in SEEDS]
    def run(v):
        i,(a,s)=v;subprocess.run([sys.executable,"-Bu",__file__,"fit","--arm",a,"--seed",str(s)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpus[i],OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"),check=True)
    with ThreadPoolExecutor(16) as ex:list(ex.map(run,enumerate(work)))
    store(ROOT/"trained/complete.json",dict(registered=sha(REG),weights={f"{a}-{s}":sha(ROOT/"trained"/f"{a}-{s}.pt") for a,s in work}))
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("op",choices=["smoke","fit","grid"]);ap.add_argument("--arm",choices=ARMS);ap.add_argument("--seed",type=int,default=SEEDS[0]);a=ap.parse_args()
    if a.op=="smoke":smoke()
    elif a.op=="grid":grid()
    else:fit(a.arm,a.seed,False)
