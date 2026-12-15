"""Distill four controlled responses to the same rendering perturbations, matched by source parent."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import numpy as np
import torch
T=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(T/"src/edge_expert_distill"),str(T/"src/edge_evening")]
from label import sha,read,write
from feasible import TrajectoryHead,trajectory_loss
from train import atomic_file
ROOT=T/"runtime/edge-source-recovery"
REG=T/"research/edge-source-recovery.md"
ARMS=("repeat-clean","copy-clean-label","recorded-recovery","live-expert-recovery")
SEEDS=(271183,271184,271185,271186)
def fit(kind,seed,small):
    torch.set_num_threads(1);torch.manual_seed(seed)
    if torch.cuda.device_count()!=1:raise ValueError("Need one bound PPU")
    h=ROOT/("engineering" if small else "captures")/"fit";proof=read(h/"complete.json")
    if proof["registered"]!=sha(REG) or proof["rows"]!=(1 if small else 2048):raise ValueError("Unregistered source exposures")
    data={}
    for k in ("z","q","aux","gt","expert"):
        p=h/(k+".npy")
        if sha(p)!=proof["files"][k]:raise ValueError("Real source feature or label changed")
        val=torch.from_numpy(np.array(np.load(p,mmap_mode="r"),copy=True)).cuda()
        data[k]=val.view(torch.bfloat16) if k in ("z","q") else val
    init=270991+(SEEDS.index(seed)%2);wp=T/f"runtime/edge-full-controls/trained-v1/sft-g2/drivor-v1-{init}/weights.pt"
    if sha(wp)!=read(wp.with_name("complete.json"))["weights_sha256"]:raise ValueError("Initialization changed")
    model=TrajectoryHead(192).cuda();model.load_state_dict(torch.load(wp,weights_only=True,map_location="cpu"));model.train()
    n=proof["rows"];epochs=1 if small else 16;bs=1 if small else 32
    opt=torch.optim.AdamW(model.parameters(),lr=.00009,weight_decay=.012);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((n+bs-1)//bs),eta_min=.000005)
    which=torch.tensor([0,0 if kind=="repeat-clean" else 1],device="cuda");target=data["expert"].clone()
    if kind in ("repeat-clean","copy-clean-label"):target[:,1]=data["expert"][:,0]
    elif kind=="recorded-recovery":target[:,1]=data["gt"][:,1]
    for e in range(epochs):
        order=np.random.default_rng(np.random.SeedSequence([seed,e])).permutation(n)
        for start in range(0,n,bs):
            ii=torch.as_tensor(order[start:start+bs],device="cuda")
            x={k:data[k][ii[:,None],which[None]].flatten(0,1) for k in ("z","q","aux")}
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred=model(x["z"],x["q"],x["aux"]).float();loss=trajectory_loss(pred,target[ii].flatten(0,1))
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();sched.step()
    dest=ROOT/("smoke-trained" if small else "trained")/f"{kind}-{seed}";dest.mkdir(parents=True,exist_ok=True);file=dest/"weights.pt"
    atomic_file(file,lambda h:torch.save(model.cpu().state_dict(),h));write(dest/"complete.json",dict(arm=kind,seed=seed,base_seed=init,weights_sha256=sha(file),epochs=epochs,pairs=n,
            capture=sha(h/"complete.json"),registered=sha(REG),base=sha(wp)))
def grid():
    gpu=os.environ["CUDA_VISIBLE_DEVICES"].split(",");jobs=[(a,s) for a in ARMS for s in SEEDS]
    if len(set(gpu))!=16 or not os.environ.get("COMPUTE_POOL_TASK") or socket.gethostname() not in ("dlch36bkb1sl1c3u-master-0","dlc1y655hnd6ohva-master-0"):raise ValueError("Unbound training node")
    def run(v):
        i,(a,s)=v;subprocess.run([sys.executable,"-Bu",__file__,"fit","--kind",a,"--seed",str(s)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu[i],OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"),check=True)
    with ThreadPoolExecutor(16) as pool:list(pool.map(run,enumerate(jobs)))
    write(ROOT/"trained/complete.json",dict(registered=sha(REG),weights={f"{a}-{s}":sha(ROOT/f"trained/{a}-{s}/weights.pt") for a,s in jobs}))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("op",choices=("fit","grid"));p.add_argument("--small",action="store_true");p.add_argument("--seed",type=int,choices=SEEDS,default=SEEDS[0]);p.add_argument("--kind",choices=ARMS,default="live-expert-recovery")
    a=p.parse_args();grid() if a.op=="grid" else fit(a.kind,a.seed,a.small)
