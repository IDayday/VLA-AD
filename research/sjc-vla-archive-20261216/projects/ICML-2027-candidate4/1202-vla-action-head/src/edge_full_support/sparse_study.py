"""Compare sparse measured returns at fixed full-A soft exposure and frozen generation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch
from torch.nn import functional as F

from calibrate import TASK, ROOT as FULL, atomic, checkpoint, labels, model_from_weights, read, sha, write
from scale_data import ROOT as LARGE, PRIOR

OUT=TASK/"runtime/edge-sparse-support"
CONTRACT=TASK/"research/edge-sparse-score-supervision.md"
GEN=271011
SEEDS=(271011,271013,271014)
ARMS=("soft-T","soft-S","sparse-T-on-T","sparse-S-on-T","sparse-S-on-S")


def build(smoke):
    dst=OUT/("smoke-data" if smoke else "data")
    if (dst/"complete.json").is_file():return
    fit=np.array(read(TASK/"runtime/edge-priority-panel/fit.json"))
    early,_=labels(GEN,False)
    ref=read(PRIOR/"complete.json")
    if sha(PRIOR/"tokens.npy")!=ref["files"]["tokens.npy"] or sha(PRIOR/"values.npy")!=ref["files"]["values.npy"]:
        raise ValueError("Wrong full teacher supervision")
    all_ids=np.load(PRIOR/"tokens.npy").astype(str)
    tsoft=np.load(PRIOR/"values.npy",mmap_mode="r")
    if smoke:
        paired=set(fit);unpaired=[i for i,v in enumerate(all_ids) if v not in paired][:4]
        at={t:i for i,t in enumerate(all_ids)}
        ix=np.array([at[i] for i in fit[:4]]+unpaired)
    else:ix=np.arange(len(all_ids))
    ts=all_ids[ix];lookup={v:i for i,v in enumerate(ts)}
    if len(lookup)!=len(ts) or len(all_ids)!=72075:raise ValueError("Full-A source identity mismatch")
    outdir=dst.parent;outdir.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=outdir) as temp:
        stage=Path(temp)/"inputs";stage.mkdir();n=len(ts)
        x=np.lib.format.open_memmap(stage/"x.npy",mode="w+",dtype=np.float32,shape=(n,64,224))
        soft_s=np.lib.format.open_memmap(stage/"soft-s.npy",mode="w+",dtype=np.float32,shape=(n,64,2))
        seen=np.zeros(n,bool);parts={}
        for i in range(16):
            cell=LARGE/f"part-{i:02}";a=cell/"actions.npz";ext=cell/"teacher-values.npz"
            cap=read(cell/"complete.json");teacher=read(cell/"teacher-complete.json")
            if sha(a)!=cap["actions_sha256"] or sha(ext)!=teacher["values_sha256"]:raise ValueError("Unbound student menu")
            with np.load(ext) as p,np.load(a) as z:
                ids=z["tokens"].astype(str)
                if not np.array_equal(p["tokens"].astype(str),ids):raise ValueError("Different scored actions")
                pairs=[(j,lookup[t]) for j,t in enumerate(ids) if t in lookup]
                if not pairs:continue
                si,di=map(np.asarray,zip(*pairs,strict=True))
                if np.any(seen[di]) or sha(cell/"latent.npy")!=cap["latent_sha256"]:raise ValueError("Invalid study input")
                raw=np.load(cell/"latent.npy",mmap_mode="r");x[di]=raw[si];soft_s[di]=p["values"][si];seen[di]=True
            parts[str(i)]=[sha(cell/"complete.json"),sha(cell/"teacher-complete.json")]
        if not seen.all():raise ValueError("Missing source rows")
        x.flush();soft_s.flush();del x,soft_s
        soft=np.array(tsoft[ix],dtype=np.float32);np.save(stage/"soft-t.npy",soft)
        pairs=[(i,lookup[t]) for i,t in enumerate(fit) if t in lookup]
        fi,selected=map(np.asarray,zip(*pairs,strict=True))
        if len(fi)!=(4 if smoke else 5120) or not np.array_equal(soft[selected],early["soft-teacher"][fi]):
            raise ValueError("5k subset soft-T values differ from the full-A supervision")
        np.savez(stage/"subset.npz",index=selected,native_s=early["native-student"][fi],
                 native_s_on_t=early["native-soft-mix"][fi],native_t_on_t=early["teacher-native-soft-mix"][fi])
        np.save(stage/"tokens.npy",ts)
        files={p.name:sha(p) for p in stage.iterdir()}
        write(stage/"complete.json",{"rows":n,"subset":len(fi),"source_parts":parts,"contract":sha(CONTRACT),"files":files})
        stage.rename(dst)


def train(arm,seed,smoke):
    src=OUT/("smoke-data" if smoke else "data");r=read(src/"complete.json")
    dst=OUT/("engineering" if smoke else "trained")/f"{arm}-{seed}"
    if (dst/"complete.json").is_file():
        d=read(dst/"complete.json")
        if d["data_sha256"]!=sha(src/"complete.json") or d["weights_sha256"]!=sha(dst/"weights.pt"):raise ValueError("Changed previous sparse fit")
        return
    b="soft-s.npy" if arm in ("soft-S","sparse-S-on-S") else "soft-t.npy"
    for f in ("x.npy",b,"subset.npz"):
        if sha(src/f)!=r["files"][f]:raise ValueError("Signed full-A input changed")
    y=np.array(np.load(src/b,mmap_mode="r"),copy=True);before=y.copy()
    with np.load(src/"subset.npz") as z:
        idx=z["index"];rest=np.ones(len(y),bool);rest[idx]=False
        if arm=="sparse-S-on-S":y[idx]=.5*y[idx]+.5*z["native_s"]
        if arm=="sparse-S-on-T":y[idx]=z["native_s_on_t"]
        if arm=="sparse-T-on-T":y[idx]=z["native_t_on_t"]
    if not np.array_equal(y[rest],before[rest]):raise ValueError("Unmeasured native targets were assigned")
    x=torch.from_numpy(np.load(src/"x.npy",mmap_mode="c")).to("cuda");y=torch.tensor(y,device="cuda")
    base=checkpoint(GEN,"original");weight=read(base.with_name("complete.json"))["weights_sha256"]
    model=model_from_weights(base,weight);head=model.value.to("cuda").requires_grad_(True).train()
    n=len(y);bs=min(64,n);epochs=2 if smoke else 12
    opt=torch.optim.AdamW(head.parameters(),lr=.00032,weight_decay=.015)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((n+bs-1)//bs),eta_min=.000032)
    for e in range(epochs):
        order=np.random.default_rng(np.random.SeedSequence([seed,e])).permutation(n)
        for i in range(0,n,bs):
            ind=torch.as_tensor(order[i:i+bs],device="cuda");scores=y[ind];logits=head(x[ind]);prob=logits.sigmoid()
            loss=.30*F.binary_cross_entropy_with_logits(logits,scores)-.15*(F.softmax(scores/.08,dim=1)*F.log_softmax(prob/.08,dim=1)).sum(1).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True);opt.step();sched.step()
    head.cpu().eval();w=dst/"weights.pt";atomic(w,lambda s:torch.save(head.state_dict(),s))
    write(dst/"complete.json",{"method":arm,"seed":seed,"generator":weight,"rows":n,"native_rows":len(idx) if arm.startswith("sparse") else 0,
          "weights_sha256":sha(w),"data_sha256":sha(src/"complete.json"),"objective_contract":sha(CONTRACT),"epochs":epochs})


def grid():
    if socket.gethostname()!="dlch36bkb1sl1c3u-master-0" or torch.cuda.device_count()!=16:raise ValueError("Expected the designated full 16-PPU node")
    build(False)
    dev=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(set(dev))!=16:raise ValueError("Repeated physical device")
    work=[(arm,seed)for arm in ARMS for seed in SEEDS]
    def worker(lane):
        i,(arm,s)=lane
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev[i],OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        subprocess.run([sys.executable,"-B",__file__,"fit","--arm",arm,"--seed",str(s)],check=True,env=env)
    with ThreadPoolExecutor(len(work)) as pool:list(pool.map(worker,enumerate(work)))
    write(OUT/"trained/complete.json",{"weights":{f"{a}-{s}":sha(OUT/"trained"/f"{a}-{s}"/"weights.pt") for a,s in work},"contract":sha(CONTRACT)})


def panel(role,workers):
    proof=read(OUT/"trained/complete.json");root=OUT/role;src=FULL/role/"sft-g2"/f"winner-{GEN}";cap=read(src/"complete.json")
    if sha(src/"latent.npy")!=cap["latent_sha256"] or sha(src/"actions.npz")!=cap["actions_sha256"]:raise ValueError("Changed evaluation candidates")
    x=torch.from_numpy(np.load(src/"latent.npy",mmap_mode="c"))
    with np.load(src/"actions.npz") as z:ids=z["tokens"];p=z["poses"]
    names=sorted(proof["weights"]);poses=[]
    for name in names:
        w=OUT/"trained"/name/"weights.pt"
        if sha(w)!=proof["weights"][name]:raise ValueError("Unfrozen evaluation head")
        head=model_from_weights(checkpoint(GEN,"original")).value.eval();head.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
        with torch.inference_mode():slot=torch.cat([head(a) for a in x.split(64)]).sigmoid().mean(-1).argmax(1).numpy()
        poses.append(p[np.arange(len(ids)),slot])
    f=root/"actions.npz";atomic(f,lambda out:np.savez(out,tokens=ids,candidate_ids=np.tile(names,(len(ids),1)),poses=np.stack(poses,1)))
    def run(v):
        dest=root/v
        if (dest/"complete.json").is_file():return
        with TemporaryDirectory(dir=root) as tmp:
            stage=Path(tmp)/"result"
            subprocess.run([sys.executable,"-B",str(TASK/"src/score_candidates.py"),"--protocol",v,"--split","TRAIN","--input",str(f),
                "--output",str(stage),"--workers",str(workers),"--batch-size","64","--verify-per-scene","1"],check=True,env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"))
            stage.rename(dest)
    with ThreadPoolExecutor(2) as pool:list(pool.map(run,("v1","v2")))
    mapping=dict(zip(np.load(TASK/"runtime/corpus-raw/TRAIN/token.npy").astype(str),np.load(TASK/"runtime/corpus-raw/TRAIN/session.npy").astype(str),strict=True))
    groups,ix,cnt=np.unique([mapping[t] for t in ids],return_counts=True,return_inverse=True)
    draws=np.random.default_rng(271061).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000);out={}
    for v,m in (("v1","score"),("v2","score_no_ec")):
        d=root/v;meta=read(d/"complete.json")
        if sha(f)!=meta["input_sha256"] or sha(d/"metrics.npy")!=meta["files_sha256"]["metrics.npy"] or not np.array_equal(np.load(d/"tokens.npy"),ids):raise ValueError("Incorrect native sparse evaluation")
        matrix=100*np.load(d/"metrics.npy")[:,:,meta["metric_names"].index(m)].astype(np.float64)
        values={a:matrix[:,[names.index(f"{a}-{s}") for s in SEEDS]].mean(1) for a in ARMS}
        out[v]={"means":{a:float(y.mean()) for a,y in values.items()},"deltas":{}}
        for a,b in [("sparse-S-on-T","sparse-T-on-T"),("sparse-S-on-T","soft-T"),("sparse-S-on-S","soft-S"),("soft-S","soft-T")]:
            y=values[a]-values[b];sums=np.bincount(ix,weights=y);out[v]["deltas"][a+" minus "+b]=[float(y.mean()),np.quantile(draws@sums/(draws@cnt),[.025,.975]).tolist()]
    write(root/"complete.json",{"contract":sha(CONTRACT),"rows":len(ids),"recordings":len(groups),"protocols":out})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("smoke","fit","grid","panel"));p.add_argument("--arm",choices=ARMS);p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--role",choices=("design","confirm"));p.add_argument("--workers",type=int,default=16);a=p.parse_args();torch.set_num_threads(2 if a.phase=="panel" else 1)
    if a.phase=="smoke":
        build(True)
        for arm in ARMS:train(arm,GEN,True)
        write(OUT/"engineering/complete.json",{"rows":8,"subset":4,"methods":ARMS,"contract":sha(CONTRACT)})
    elif a.phase=="fit":train(a.arm,a.seed,False)
    elif a.phase=="grid":grid()
    else:panel(a.role,a.workers)
