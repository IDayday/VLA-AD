"""Fit a compact driving head to a behavior-aligned representative of a high-return action set."""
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

from menu import TASK,sha
sys.path.insert(0,str(TASK/"src/edge_proposals"))
from full_fit import bound_train,verified_npy,SOURCE
from direct_actor import trajectory_loss
from edge_student.model import TrajectoryHead
from train import atomic_file,json_file

ROOT=TASK/"runtime/edge-feasible-imitation"
SCALE=TASK/"runtime/edge-scale-support"
CONTRACT=TASK/"research/edge-feasible-imitation.md"
ARMS=("continue-drivor","continue-demo","soft-winner","native-winner","nearest-demo","feasible-soft","feasible-demo","feasible-drivor")
INITIAL=(270991,270992)

def read(p):return json.loads(p.read_bytes())

def distance(p,ref):
    diff=p[:,:,:,:2]-ref[:,None,:,:2]
    dh=p[:,:,:,2]-ref[:,None,:,2]
    return np.linalg.norm(diff,axis=-1).mean(-1)+1.5*np.abs(np.arctan2(np.sin(dh),np.cos(dh))).mean(-1)

def prepare():
    dest=ROOT/"targets";dest.mkdir(parents=True,exist_ok=True)
    source=read(SOURCE/"complete.json");roster=np.load(SOURCE/"token.npy")[np.load(SOURCE/"fit-rows.npy")].astype(str)
    base=SCALE/"packed";valid=read(base/"complete.json");full=read(SCALE/"actions-complete.json")
    for name in ("native-student.npy","soft-student.npy","tokens.npy"):
        if sha(base/name)!=valid["files"][name]:raise ValueError("Stored dense scores changed")
    if len(roster)!=72075 or not np.array_equal(roster,np.load(base/"tokens.npy").astype(str)):raise ValueError("Full A source alignment changed")
    gt=np.array(verified_npy(SOURCE,source,"gt.npy"),copy=False);teacher=np.array(verified_npy(SOURCE,source,"teacher.npy"),copy=False)
    hard=np.load(base/"native-student.npy",mmap_mode="r");soft=np.load(base/"soft-student.npy",mmap_mode="r")
    lookup={t:i for i,t in enumerate(roster)};seen=np.zeros(len(roster),bool)
    targets=np.empty((len(roster),len(ARMS),8,3),np.float32);scores=np.zeros((len(roster),len(ARMS)-2,2));sizes=[]
    for name,digest in full["receipts_sha256"].items():
        d=SCALE/name
        if sha(d/"complete.json")!=digest or sha(d/"actions.npz")!=read(d/"complete.json")["actions_sha256"]:raise ValueError("Actions changed")
        with np.load(d/"actions.npz") as z:
            ids=np.asarray([lookup[t] for t in z["tokens"].astype(str)]);p=z["poses"]
        if seen[ids].any() or len(set(ids))!=len(ids):raise ValueError("Repeated target source row")
        seen[ids]=True
        for st in range(0,len(ids),256):
            row=ids[st:st+256];p0=p[st:st+256];rx=np.arange(len(row));h=hard[row];s=soft[row].mean(-1)
            hmin=h.min(-1);allowed=hmin>=hmin.max(1,keepdims=True)-.02
            gd=distance(p0,gt[row]);td=distance(p0,teacher[row])
            choices=[s.argmax(1),h.mean(-1).argmax(1),gd.argmin(1),np.where(allowed,s,-np.inf).argmax(1),
                     np.where(allowed,gd,np.inf).argmin(1),np.where(allowed,td,np.inf).argmin(1)]
            targets[row,0]=teacher[row];targets[row,1]=gt[row];sizes.extend(allowed.sum(1).tolist())
            for j,i in enumerate(choices):
                targets[row,j+2]=p0[rx,i];scores[row,j]=h[rx,i]
    if not seen.all() or not np.isfinite(targets).all():raise ValueError("Incomplete A selected trajectories")
    atomic_file(dest/"targets.npy",lambda f:np.save(f,targets,allow_pickle=False))
    atomic_file(dest/"source-tokens.npy",lambda f:np.save(f,roster,allow_pickle=False))
    json_file(dest/"complete.json",dict(rows=len(roster),arms=ARMS,feasible_count_median=float(np.median(sizes)),
              selected_source_returns={a:av.tolist() for a,av in zip(ARMS[2:],scores.mean(0),strict=True)},
              source=sha(SOURCE/"complete.json"),action_sha=sha(SCALE/"actions-complete.json"),native_sha=sha(base/"complete.json"),
              targets_sha256=sha(dest/"targets.npy"),roster_sha256=sha(dest/"source-tokens.npy"),registered=sha(CONTRACT)))

def train(arm,initial,small):
    torch.set_num_threads(1);torch.manual_seed(initial+117)
    device=torch.device("cuda:0")
    if torch.cuda.device_count()!=1:raise ValueError("One bound PPU per fitted direct policy")
    mapped,orig,src,bound=bound_train("sft-g2","fit");table=ROOT/"targets";signature=read(table/"complete.json")
    if sha(table/"targets.npy")!=signature["targets_sha256"] or not np.array_equal(mapped.tokens,np.load(table/"source-tokens.npy")):raise ValueError("Stale target or feature file")
    init=TASK/f"runtime/edge-full-controls/trained-v1/sft-g2/drivor-v1-{initial}/weights.pt"
    if sha(init)!=read(init.with_name("complete.json"))["weights_sha256"]:raise ValueError("Baseline initialization changed")
    model=TrajectoryHead(192).to(device);model.load_state_dict(torch.load(init,map_location="cpu",weights_only=True));model.train()
    if small:
        chosen=np.arange(8);z=mapped.gather(chosen);feat={k:v.to(device) for k,v in z.items()};order=torch.arange(8,device=device)
    else:
        chosen=np.arange(len(orig));raw=mapped.resident(device);feat=raw;order=raw["storage_order"]
    def copy(a):return torch.from_numpy(np.array(a,copy=True)).to(device)
    labels=copy(np.load(table/"targets.npy",mmap_mode="r")[chosen,ARMS.index(arm)]);gt=copy(verified_npy(SOURCE,src,"gt.npy")[chosen])
    aux=copy(verified_npy(SOURCE,src,"fit-aux.npy")[chosen]);epochs=1 if small else 3;bs=4 if small else 96
    opt=torch.optim.AdamW(model.parameters(),lr=.00007,weight_decay=.012)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((len(chosen)+bs-1)//bs),eta_min=.000003)
    hist=[]
    for e in range(epochs):
        order_cpu=np.random.default_rng(np.random.SeedSequence([initial+117,e])).permutation(len(chosen))
        agg=0.
        for j in range(0,len(chosen),bs):
            pick=torch.as_tensor(order_cpu[j:j+bs],device=device);coords=order[pick]
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                p=model(feat["z"][coords],feat["query"][coords],aux[pick]).float()
                loss=.2*trajectory_loss(p,gt[pick])+.8*trajectory_loss(p,labels[pick])
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();sched.step()
            agg+=float(loss.detach())*len(pick)
        hist.append(agg/len(chosen))
    root=ROOT/("smoke" if small else "trained")/f"{arm}-{initial}";root.mkdir(parents=True,exist_ok=True)
    p=root/"weights.pt";atomic_file(p,lambda f:torch.save(model.cpu().eval().state_dict(),f))
    json_file(root/"complete.json",dict(arm=arm,initial=initial,init_sha256=sha(init),weights_sha256=sha(p),data=sha(table/"complete.json"),
              observations=bound,rows=len(chosen),epochs=epochs,history=hist,registered=sha(CONTRACT)))

def grid():
    from socket import gethostname
    visible=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(set(visible))!=16 or not os.environ.get("COMPUTE_POOL_TASK") or gethostname() not in ("dlc1y655hnd6ohva-master-0","dlch36bkb1sl1c3u-master-0"):raise ValueError("Unbound training node")
    works=[(a,s) for a in ARMS for s in INITIAL]
    def run(item):
        j,(a,s)=item
        subprocess.run([sys.executable,"-Bu",__file__,"fit","--arm",a,"--initial",str(s)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=visible[j],OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"),check=True)
    with ThreadPoolExecutor(16) as ex:list(ex.map(run,enumerate(works)))
    json_file(ROOT/"trained/complete.json",dict(registered=sha(CONTRACT),weights={f"{a}-{s}":sha(ROOT/"trained"/f"{a}-{s}"/"weights.pt") for a,s in works}))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["prepare","smoke","fit","grid"]);p.add_argument("--arm",choices=ARMS,default="feasible-demo");p.add_argument("--initial",type=int,choices=INITIAL,default=INITIAL[0]);a=p.parse_args()
    if a.action=="prepare":prepare()
    elif a.action=="grid":grid()
    else:train(a.arm,a.initial,a.action=="smoke")
