"""Replicate full supervision on a fixed full-A generator under new optimization seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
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
from calibrate import TASK,atomic,model_from_weights,read,sha,write
from scale_data import ROOT as LARGE
from scale_fit import standard_data,reference
from scale_eval import choice

OUT=TASK/"runtime/edge-scale-replication"
CONTRACT=TASK/"research/edge-scale-optimization-replication.md"
METHODS=("soft-T","soft-S","nativeS-softT","nativeS-softS")
SEEDS=(271011,271013,271014)


def fit(method,seed,smoke=False):
    if torch.cuda.device_count()!=1:raise ValueError("Each independent scorer fit needs one bound PPU")
    dst=OUT/("engineering" if smoke else "trained")/f"{method}-{seed}"
    base=reference(smoke);signed=read(base.with_name("complete.json"))
    model=model_from_weights(base,signed["weights_sha256"])
    head=model.value.requires_grad_(True).to("cuda").train()
    x,y=standard_data(method,smoke);x=torch.from_numpy(np.array(x,copy=True)).to("cuda");y=torch.from_numpy(np.array(y,copy=True)).float().to("cuda")
    n=len(x);bs=min(64,n);epochs=2 if smoke else 12
    if n!=(8 if smoke else 72075) or x.shape!=(n,64,224) or y.shape!=(n,64,2):raise ValueError("Changed supervised score population")
    source=None if smoke else sha(LARGE/"packed/complete.json")
    meta={"method":method,"optimizer_seed":seed,"rows":n,"generator_sha256":signed["weights_sha256"],"contract":sha(CONTRACT),"source":source,"epochs":epochs}
    w=dst/"weights.pt";receipt=dst/"complete.json"
    if receipt.exists():
        old=read(receipt)
        if old["identity"]!=meta or old["weights_sha256"]!=sha(w):raise ValueError("Earlier replication differs")
        return
    opt=torch.optim.AdamW(head.parameters(),lr=.00032,weight_decay=.015)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((n+bs-1)//bs),eta_min=.000032)
    for e in range(epochs):
        perm=np.random.default_rng(np.random.SeedSequence([seed,e])).permutation(n)
        for i in range(0,n,bs):
            ix=torch.as_tensor(perm[i:i+bs],device="cuda");hidden=head[:-1](x[ix]);z=head[-1](hidden);target=y[ix]
            loss=.30*F.binary_cross_entropy_with_logits(z,target)-.15*(F.softmax(target/.08,1)*F.log_softmax(z.sigmoid()/.08,1)).sum(1).mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True);opt.step();sched.step()
    head.cpu().eval();state=model.state_dict()
    equal=None
    if seed==SEEDS[0]:
        prior=LARGE/("engineering" if smoke else "trained")/method
        if sha(prior/"weights.pt")!=read(prior/"complete.json")["weights_sha256"]:raise ValueError("Invalid original scorer reference")
        previous=torch.load(prior/"weights.pt",map_location="cpu",weights_only=True)
        if set(previous)!=set(state) or any(not torch.equal(value,previous[k]) for k,value in state.items()):
            raise ValueError("Registered seed did not reproduce the exact parameter tensors")
        equal=True
    atomic(w,lambda stream:torch.save(state,stream));write(receipt,{"identity":meta,"weights_sha256":sha(w),"reference_parameter_exact":equal})


def grid():
    dev=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(set(dev))!=16 or torch.cuda.device_count()!=16 or socket.gethostname()!="dlch36bkb1sl1c3u-master-0":raise ValueError("Wrong 16-PPU node")
    works=[(m,s) for m in METHODS for s in SEEDS]
    def run(cell):
        i,(m,s)=cell;env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev[i],OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
        subprocess.run([sys.executable,"-B",__file__,"fit","--method",m,"--seed",str(s)],env=env,check=True)
    with ThreadPoolExecutor(len(works)) as proc:list(proc.map(run,enumerate(works)))
    write(OUT/"trained/complete.json",{"contract":sha(CONTRACT),"weights":{f"{m}-{s}":sha(OUT/"trained"/f"{m}-{s}"/"weights.pt") for m,s in works}})


@torch.inference_mode()
def export(split):
    import sys
    sys.path.insert(0,str(TASK/"src/edge_proposals"))
    from full_eval import external_observation
    grid=read(OUT/"trained/complete.json");lock=LARGE/"evaluation/base/design/freeze.json";original=read(lock)
    if grid["contract"]!=sha(CONTRACT) or any(m not in original["lambda"] for m in METHODS):raise ValueError("Missing original B tradeoff controls")
    mapped,aux,feature_sha=external_observation("sft-g2",split)
    if len(mapped.tokens)!=(12146 if split=="TEST" else 5912):raise ValueError("Partial external roster")
    generator=model_from_weights(reference(False));heads={};names=[]
    for m in METHODS:
        for seed in SEEDS:
            k=f"{m}-{seed}";names.append(k);w=OUT/"trained"/k/"weights.pt"
            mo=model_from_weights(w,grid["weights"][k])
            for param,t in generator.state_dict().items():
                if not param.startswith("value.") and not torch.equal(t,mo.state_dict()[param]):raise ValueError("Generator changed during optimization")
            heads[k]=(mo.value,original["lambda"][m])
    result={k:[] for k in names}
    for i in range(0,len(aux),32):
        ix=np.arange(i,min(i+32,len(aux)));view=mapped.gather(ix);latent=[];hook=generator.value.register_forward_pre_hook(lambda mod,args:latent.append(args[0]))
        try:poses,_=generator(view["z"],view["query"],torch.from_numpy(aux[ix]))
        finally:hook.remove()
        for k,(head,c) in heads.items():
            s=choice(head(latent[0]),c);result[k].append(poses[torch.arange(len(ix)),s].numpy())
    dst=OUT/split;files={}
    for k,parts in result.items():
        poses=np.concatenate(parts);f=dst/(k+".json")
        payload=dict(zip(mapped.tokens.tolist(),poses.tolist(),strict=True))
        atomic(f,lambda out:out.write(json.dumps(payload,separators=(",",":"),allow_nan=False).encode()));files[k]=sha(f)
    write(dst/"exports.json",{"contract":sha(CONTRACT),"n":len(aux),"params":sha(OUT/"trained/complete.json"),"choices":sha(lock),
          "lambda":{m:original["lambda"][m] for m in METHODS},"feature_binding":feature_sha,"predictions":files})


def score(split,v,workers):
    dst=OUT/split;ex=read(dst/"exports.json");final=dst/("native-"+v)
    if ex["choices"]!=sha(LARGE/"evaluation/base/design/freeze.json") or any(sha(dst/(k+".json"))!=h for k,h in ex["predictions"].items()):
        raise ValueError("Different frozen seed-ensemble trajectories")
    if not (final/"complete.json").exists():
        with TemporaryDirectory(dir=dst) as tmp:
            stage=Path(tmp)/"native";cmd=[sys.executable,"-B",str(TASK/"src/score_policies.py"),"--protocol",v,"--split",split,
                  "--workers",str(workers),"--output",str(stage)]
            for k in ex["predictions"]:cmd+=["--predictions",f"{k}={dst/(k+'.json')}"]
            subprocess.run(cmd,check=True,env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"));stage.rename(final)
    d=read(final/"complete.json")
    if not d["full_split_covered"] or d["scenes"]!=ex["n"] or set(d["models"])!=set(ex["predictions"]) or any(d["predictions"][k]["sha256"]!=h for k,h in ex["predictions"].items()) or (v=="navhard" and d["groups"]!=225):
        raise ValueError("Incomplete native replication")
    write(dst/(v+"-verified.json"),{"receipt":sha(final/"complete.json"),"scores":{m:x["value"] for m,x in d["models"].items()},"contract":sha(CONTRACT)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("smoke","fit","grid","export","score"))
    p.add_argument("--method",choices=METHODS);p.add_argument("--seed",type=int,choices=SEEDS);p.add_argument("--split",choices=("TEST","NAVHARD"))
    p.add_argument("--protocol",choices=("v1","v2","navhard"));p.add_argument("--workers",type=int,default=40)
    a=p.parse_args();torch.set_num_threads(6 if a.phase=="export" else 1)
    if a.phase=="smoke":
        for m in METHODS:fit(m,SEEDS[0],True)
        write(OUT/"engineering/complete.json",{"exact_controls":list(METHODS),"rows":8,"contract":sha(CONTRACT)})
    elif a.phase=="fit":fit(a.method,a.seed)
    elif a.phase=="grid":grid()
    elif a.phase=="export":export(a.split)
    else:score(a.split,a.protocol,a.workers)
