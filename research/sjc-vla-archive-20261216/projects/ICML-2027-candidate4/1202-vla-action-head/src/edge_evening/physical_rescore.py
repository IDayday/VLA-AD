"""Recompute native labels after a joint kinematic action change, holding the soft label fixed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch
from torch.nn import functional as F
from physical import ROOT as GEOMETRY, SEEDS as SHAPE_SEEDS, TASK, SOURCE, PACK, LABEL, Physical,inverse_controls,integrate
from dense import original
from menu import encode,decode,sha
from advantage import read,store
from capture import arrays
from train import atomic_file

ROOT=TASK/"runtime/edge-physical-rescore"
REG=TASK/"research/edge-physical-score-alignment.md"
KINDS=("teacher-soft","old-native-mix","new-native-mix","new-native-only")
SEEDS=(271151,271152,271153,271154)

def geometries(small=False):
    if small:
        paths=[GEOMETRY/"smoke"/"forward-teacher-271141.pt"];name="forward-teacher"
    else:
        f=read(GEOMETRY/"frozen-policy.json");name=f["geometry_for_rescoring"]
        paths=[GEOMETRY/"trained"/f"{name}-{s}.pt" for s in SHAPE_SEEDS]
    if not name.startswith("forward-"):raise ValueError("Expected predeclared feasible action family")
    nets=[]
    for p in paths:
        if sha(p)!=read(p.with_suffix(".json"))["weights_sha256"]:raise ValueError("Physical decoder changed")
        m=Physical(True);m.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"));nets.append(m.eval())
    return name,nets

@torch.inference_mode()
def new_menu(x,aux,nets,prior):
    old=decode(x[...,192:].reshape(*x.shape[:2],8,4));nom=inverse_controls(old,aux,True)
    corr=torch.stack([1.5*m.motion(x).reshape(*x.shape[:2],8,2).tanh() for m in nets]).mean(0)
    p=integrate(nom+corr,aux,True);out=torch.cat((x[...,:192],encode(p).flatten(-2)),-1)
    return p,out,prior(x).sigmoid(),prior(out).sigmoid()

def capture(split,small):
    torch.set_num_threads(5);kind,nets=geometries(small);prior=original().value;raw_binding=None
    if split=="fit":
        if not small and not (GEOMETRY/"frozen-policy.json").is_file():raise ValueError("A native geometry refit needs its B decision")
        old=TASK/"runtime/edge-full-support/fit/sft-g2/winner-271011"
        source=read(old/"complete.json")
        if sha(old/"actions.npz")!=source["actions_sha256"]:raise ValueError("Changed original 5,120-scene source")
        with np.load(old/"actions.npz") as d:t=d["tokens"].astype(str)
        if len(t)!=5120:raise ValueError("Wrong source cohort")
        if small:t=t[:8]
        tokens=np.load(PACK/"tokens.npy").astype(str);look={k:i for i,k in enumerate(tokens)};ids=np.asarray([look[k] for k in t])
        if not np.array_equal(np.load(LABEL/"tokens.npy")[ids].astype(str),t):raise ValueError("Teacher roster is not aligned")
        x=np.load(PACK/"latent.npy",mmap_mode="r");u=np.load(SOURCE/"fit-aux.npy",mmap_mode="r");raw_binding=sha(old/"complete.json")
    else:
        if split!="design" and not (ROOT/"frozen-policy.json").is_file():raise ValueError("Score-head B nomination required")
        from physical_eval import assets
        t,_,x,_,u=assets(split);ids=np.arange(len(t));raw_binding=sha(TASK/("runtime/edge-dense-opportunity" if split=="design" else "runtime/edge-credible-ties")/"cohorts"/split/"complete.json")
    n=len(t);where=ROOT/("smoke" if small else "cohorts")/split;where.mkdir(parents=True,exist_ok=True)
    p=np.empty((n,64,8,3),np.float32);zfile=where/"latent.pending.npy";z=np.lib.format.open_memmap(zfile,mode="w+",dtype=np.float32,shape=(n,64,224))
    before=np.empty((n,64,2),np.float32);after=np.empty_like(before)
    for st in range(0,n,80):
        ii=ids[st:st+80];x0=torch.from_numpy(np.array(x[ii],copy=True));a=torch.from_numpy(np.array(u[ii],copy=True));ps,xn,s0,s1=new_menu(x0,a,nets,prior)
        end=st+len(ii);p[st:end]=ps.numpy();z[st:end]=xn.numpy();before[st:end]=s0.numpy();after[st:end]=s1.numpy()
    z.flush();del z;zfile.replace(where/"latent.npy")
    arrays(where/"commands.npz",tokens=t,poses=p,candidate_ids=np.broadcast_to(np.arange(64),(n,64)))
    arrays(where/"priors.npz",before=before,after=after)
    edges=np.diff(np.concatenate([np.zeros((n,64,1,2),np.float32),p[:,:,:,:2]],2),axis=2)
    last_yaw=np.concatenate([np.zeros((n,64,1),np.float32),p[:,:,:-1,2]],2);dh=p[:,:,:,2]-last_yaw
    mid=last_yaw+.5*np.arctan2(np.sin(dh),np.cos(dh));ds=edges[:,:,:,0]*np.cos(mid)+edges[:,:,:,1]*np.sin(mid)
    if ds.min()<-.00003 or not np.isfinite(p).all():raise ValueError("Decoded motion violates nonnegative arc lengths")
    files={"commands":sha(where/"commands.npz"),"latent":sha(where/"latent.npy"),"priors":sha(where/"priors.npz")}
    if split=="fit":
        soft=np.array(np.load(LABEL/"values.npy",mmap_mode="r")[ids]);old=np.array(np.load(PACK/"native-student.npy",mmap_mode="r")[ids])
        arrays(where/"source-controls.npz",soft_teacher=soft,native_old=old);files["source_controls"]=sha(where/"source-controls.npz")
    store(where/"complete.json",dict(rows=n,geometry=kind,source_binding=raw_binding,files=files,min_projected_forward_step=float(ds.min()),geometry_freeze=None if small else sha(GEOMETRY/"frozen-policy.json")))

def native(split,v,small):
    home=ROOT/("smoke" if small else "cohorts")/split;p=home/"commands.npz";b=read(home/"complete.json");dst=home/("native-"+v)
    if sha(p)!=b["files"]["commands"]:raise ValueError("Changed physically corrected trajectories")
    if not (dst/"complete.json").exists():
        with TemporaryDirectory(dir=home) as tmp:
            stage=Path(tmp)/"native"
            subprocess.run([sys.executable,"-Bu",str(TASK/"src/score_candidates.py"),"--split","TRAIN","--protocol",v,"--workers","1" if small else "30",
                 "--input",str(p),"--output",str(stage),"--batch-size","64","--verify-per-scene","64" if small else "1"],env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"),check=True)
            stage.rename(dst)
    proof=read(dst/"complete.json");key="score" if v=="v1" else "score_no_ec"
    if proof["input_sha256"]!=b["files"]["commands"] or proof["verified"]<b["rows"] or sha(dst/"metrics.npy")!=proof["files_sha256"]["metrics.npy"]:raise ValueError("New physical action replay failed verification")
    with np.load(p) as f:
        if not np.array_equal(f["tokens"],np.load(dst/"tokens.npy")) or not np.array_equal(f["candidate_ids"],np.load(dst/"candidate_ids.npy")):raise ValueError("Changed new-action labels")
    score=np.load(dst/"metrics.npy",mmap_mode="r")[:,:,proof["metric_names"].index(key)]
    store(home/(v+"-verified.json"),dict(rows=b["rows"],metric=key,mean_all_commands=float(score.mean()),native=sha(dst/"complete.json")))

def labels(split,small):
    home=ROOT/("smoke" if small else "cohorts")/split;cols=[]
    for v in ("v1","v2"):
        p=home/("native-"+v);r=read(p/"complete.json");b=read(home/(v+"-verified.json"))
        if b["native"]!=sha(p/"complete.json"):raise ValueError("Invalid new action label")
        cols.append(np.load(p/"metrics.npy",mmap_mode="r")[:,:,r["metric_names"].index(b["metric"])].astype(np.float32))
    return np.stack(cols,-1)

def fit(kind,seed,small):
    torch.set_num_threads(1);torch.manual_seed(seed)
    if torch.cuda.device_count()!=1:raise ValueError("One bound accelerator per fitted score head")
    home=ROOT/("smoke" if small else "cohorts")/"fit";x=torch.from_numpy(np.array(np.load(home/"latent.npy"),copy=True)).cuda()
    ynew=labels("fit",small)
    with np.load(home/"source-controls.npz") as f:soft=f["soft_teacher"];old=f["native_old"]
    y=torch.from_numpy({"teacher-soft":soft,"old-native-mix":.5*(old+soft),"new-native-mix":.5*(ynew+soft),"new-native-only":ynew}[kind]).cuda()
    head=original().value.requires_grad_(True).cuda().train()
    epochs=2 if small else 12;bs=4 if small else 64;n=len(x);opt=torch.optim.AdamW(head.parameters(),lr=.00032,weight_decay=.015)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((n+bs-1)//bs),eta_min=.000032)
    for e in range(epochs):
        order=np.random.default_rng(np.random.SeedSequence([seed,e])).permutation(n)
        for i in range(0,n,bs):
            ix=torch.as_tensor(order[i:i+bs],device="cuda");z=head(x[ix]);p=y[ix]
            loss=.30*F.binary_cross_entropy_with_logits(z,p)-.15*(F.softmax(p/.08,1)*F.log_softmax(z.sigmoid()/.08,1)).sum(1).mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5,error_if_nonfinite=True);opt.step();sched.step()
    out=ROOT/("smoke-trained" if small else "trained");out.mkdir(exist_ok=True,parents=True);path=out/f"{kind}-{seed}.pt";tmp=path.with_suffix(".tmp");torch.save(head.cpu().state_dict(),tmp);tmp.replace(path)
    store(path.with_suffix(".json"),dict(weights_sha256=sha(path),rows=n,epochs=epochs,method=kind,seed=seed,geometry=read(home/"complete.json")["geometry"],actual_actions=sha(home/"commands.npz"),registered=sha(REG)))

def grid():
    from socket import gethostname
    devices=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(set(devices))!=16 or not os.environ.get("COMPUTE_POOL_TASK") or gethostname() not in ("dlc1y655hnd6ohva-master-0","dlch36bkb1sl1c3u-master-0"):raise ValueError("Expected one of the two assigned nodes")
    jobs=[(k,s) for k in KINDS for s in SEEDS]
    def w(t):
        i,(k,s)=t;subprocess.run([sys.executable,"-Bu",__file__,"fit","--kind",k,"--seed",str(s)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i],OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"),check=True)
    with ThreadPoolExecutor(16) as ex:list(ex.map(w,enumerate(jobs)))
    store(ROOT/"trained/complete.json",dict(weights={f"{k}-{s}":sha(ROOT/"trained"/f"{k}-{s}.pt") for k,s in jobs},registered=sha(REG),geometry=sha(GEOMETRY/"frozen-policy.json")))

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("op",choices=["capture","native","fit","grid"]);ap.add_argument("--small",action="store_true");ap.add_argument("--split",choices=["fit","design","confirm","TEST","NAVHARD"],default="fit");ap.add_argument("--protocol",choices=["v1","v2"]);ap.add_argument("--seed",type=int,default=SEEDS[0]);ap.add_argument("--kind",choices=KINDS,default="new-native-mix");a=ap.parse_args()
    if a.op=="capture":capture(a.split,a.small)
    elif a.op=="native":native(a.split,a.protocol,a.small)
    elif a.op=="grid":grid()
    else:fit(a.kind,a.seed,a.small)
