"""Fit equal-budget direct heads to either teacher before or after native feasibility projection."""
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
from label import T,OUT,SRC,ACTIONS,REG,sha,read,write,arrays
sys.path.insert(0,str(T/"src/edge_evening"))
from feasible import distance, bound_train, TrajectoryHead, trajectory_loss
from train import atomic_file
ARMS=("drivor-plain","g2-plain","drivor-projected","g2-projected")
SEEDS=(271171,271172,271173,271174)
def base(seed):return 270991+(SEEDS.index(seed)%2)

def features(small):
    roster=read(OUT/"source-roster.json")
    if small:roster=[roster[0],roster[len(roster)//2]]
    roster=sorted(roster,key=lambda x:x["token"]);pos=np.array([r["a_index"] for r in roster]);tokens=np.array([r["token"] for r in roster])
    mapped,raw,source,bound=bound_train("sft-g2","fit")
    if not np.array_equal(mapped.tokens[pos],tokens):raise ValueError("The G2 input is from a different source split")
    root=OUT/("smoke-features" if small else "features");root.mkdir(parents=True,exist_ok=True)
    files={}
    for key,shape in (("z",(len(pos),132,2048)),("query",(len(pos),2048))):
        tmp=root/(key+".pending.npy");a=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.uint16,shape=shape)
        for st in range(0,len(pos),80):
            i=pos[st:st+80];batch=mapped.gather(i);a[st:st+len(i)]=batch[key].view(torch.uint16).numpy()
        a.flush();del a;f=root/(key+".npy");tmp.replace(f);files[key]=sha(f)
    meta=root/"state.npz";arrays(meta,tokens=tokens,a_indices=pos,aux=np.load(SRC/"fit-aux.npy",mmap_mode="r")[pos],gt=np.load(SRC/"gt.npy",mmap_mode="r")[pos])
    write(root/"complete.json",dict(rows=len(pos),feature_binding=bound,files=files,state_sha=sha(meta),source=sha(OUT/"roster-verified.json")))

def native(version,small):
    home=OUT/("smoke" if small else "capture");file=home/"commands.npz";rec=read(home/"complete.json")
    if sha(file)!=rec["commands"]:raise ValueError("Different teacher commands")
    final=home/("native-"+version)
    if not (final/"complete.json").exists():
        with TemporaryDirectory(dir=home) as tmp:
            stage=Path(tmp)/"native"
            subprocess.run([sys.executable,"-Bu",str(T/"src/score_candidates.py"),"--split","TRAIN","--protocol",version,"--input",str(file),"--output",str(stage),
                            "--workers","1" if small else "30","--verify-per-scene","2" if small else "1","--batch-size","2"],env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"),check=True)
            stage.rename(final)
    proof=read(final/"complete.json")
    with np.load(file) as z:
        if not np.array_equal(np.load(final/"tokens.npy"),z["tokens"]) or not np.array_equal(np.load(final/"candidate_ids.npy"),z["candidate_ids"]):raise ValueError("Teacher scoring roster mismatch")
    if proof["input_sha256"]!=rec["commands"] or proof["scenes"]!=rec["rows"] or sha(final/"metrics.npy")!=proof["files_sha256"]["metrics.npy"]:
        raise ValueError("Original teacher replay did not verify")
    write(home/(version+"-verified.json"),dict(rows=proof["scenes"],metric="score" if version=="v1" else "score_no_ec",receipt=sha(final/"complete.json")))

def targets(small):
    home=OUT/("smoke" if small else "capture");work=OUT/("smoke-features" if small else "features");orig=ACTIONS.parents[1]
    base_file=orig/"native-commands.npz";code=read(orig/"menu.json")["sha256"]
    if sha(base_file)!=code:raise ValueError("Prior executed proposals changed")
    with np.load(home/"commands.npz") as m:t=m["tokens"].astype(str);expert=m["poses"];indices=m["a_indices"]
    with np.load(work/"state.npz") as f:
        if not np.array_equal(t,f["tokens"]) or not np.array_equal(indices,f["a_indices"]):raise ValueError("The action and causal features do not match")
    with np.load(base_file) as original:
        roster=original["tokens"].astype(str);lookup={k:i for i,k in enumerate(roster)};ix=np.array([lookup[k] for k in t])
        ids=original["candidate_ids"];p=original["poses"][ix,:64]
        if not np.array_equal(ids,np.broadcast_to(ids[0],ids.shape)) or not np.array_equal(ids[0,:64],[f"sft-g2.271011.{j}" for j in range(64)]):
            raise ValueError("The incoming 64 physical observations differ")
    scores=[]
    for v in ("v1","v2"):
        field=read(home/(v+"-verified.json"))["metric"];d1=orig/("native-"+v);d2=home/("native-"+v);b1,b2=read(d1/"complete.json"),read(d2/"complete.json")
        if (b1["input_sha256"]!=code or sha(d1/"metrics.npy")!=b1["files_sha256"]["metrics.npy"] or not np.array_equal(np.load(d1/"tokens.npy").astype(str),roster)
            or read(home/(v+"-verified.json"))["receipt"]!=sha(d2/"complete.json")):raise ValueError("Different scoring tables")
        first=np.load(d1/"metrics.npy",mmap_mode="r")[ix,:64,b1["metric_names"].index(field)]
        new=np.load(d2/"metrics.npy",mmap_mode="r")[:,:,b2["metric_names"].index(field)];scores.append(np.concatenate((first,new),1))
    poses=np.concatenate((p,expert),axis=1);raw=np.stack(scores,axis=-1);worst=raw.min(-1);admit=worst>=worst.max(1,keepdims=True)-.02
    rows=np.arange(len(t));selected=[];choice={};returns={}
    for arm in ARMS:
        index=64 if arm.startswith("g2-") else 65
        slot=np.where(admit,distance(poses,poses[:,index]),np.inf).argmin(1) if arm.endswith("projected") else np.full(len(t),index,dtype=int)
        selected.append(poses[rows,slot]);choice[arm]=float(np.mean(slot!=index));returns[arm]=raw[rows,slot].mean(0).tolist()
    file=home/"training-targets.npz";arrays(file,tokens=t,targets=np.stack(selected,1),high_return_count=admit.sum(1))
    write(home/"targets-verified.json",dict(rows=len(t),targets=sha(file),native={v:sha(home/(v+"-verified.json")) for v in ("v1","v2")},
                 teacher_departure=choice,mean_returns=returns,registered=sha(REG),features=sha(work/"complete.json")))

def fit(arm,seed,small):
    torch.set_num_threads(1);torch.manual_seed(seed)
    if torch.cuda.device_count()!=1:raise ValueError("One PPU per fit")
    home=OUT/("smoke" if small else "capture");ft=OUT/("smoke-features" if small else "features")
    bound=read(home/"targets-verified.json");rec=read(ft/"complete.json")
    if bound["features"]!=sha(ft/"complete.json") or bound["targets"]!=sha(home/"training-targets.npz") or rec["state_sha"]!=sha(ft/"state.npz"):raise ValueError("Changed calibration data")
    def tensor(a):return torch.from_numpy(np.array(a,copy=True)).cuda()
    with np.load(home/"training-targets.npz") as t:tokens=t["tokens"];target=tensor(t["targets"][:,ARMS.index(arm)])
    with np.load(ft/"state.npz") as d:
        if not np.array_equal(tokens,d["tokens"]):raise ValueError("Training row mismatch")
        aux=tensor(d["aux"]);gt=tensor(d["gt"])
    features={}
    for key,v in rec["files"].items():
        path=ft/(key+".npy")
        if sha(path)!=v:raise ValueError("Frozen G2 features changed")
        features[key]=tensor(np.load(path,mmap_mode="r")).view(torch.bfloat16)
    init=T/f"runtime/edge-full-controls/trained-v1/sft-g2/drivor-v1-{base(seed)}/weights.pt"
    if sha(init)!=read(init.with_name("complete.json"))["weights_sha256"]:raise ValueError("Base direct head changed")
    model=TrajectoryHead(192).cuda();model.load_state_dict(torch.load(init,weights_only=True,map_location="cpu"));model.train()
    n=len(tokens);epochs=1 if small else 12;bs=2 if small else 64
    opt=torch.optim.AdamW(model.parameters(),lr=.00010,weight_decay=.012)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((n+bs-1)//bs),eta_min=.000005)
    for ep in range(epochs):
        order=np.random.default_rng(np.random.SeedSequence([seed,ep])).permutation(n)
        for st in range(0,n,bs):
            ii=tensor(order[st:st+bs])
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred=model(features["z"][ii],features["query"][ii],aux[ii]).float()
                loss=.2*trajectory_loss(pred,gt[ii])+.8*trajectory_loss(pred,target[ii])
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();sched.step()
    out=OUT/("smoke-trained" if small else "trained")/f"{arm}-{seed}";out.mkdir(parents=True,exist_ok=True)
    path=out/"weights.pt";atomic_file(path,lambda h:torch.save(model.cpu().state_dict(),h))
    write(out/"complete.json",dict(rows=n,epochs=epochs,initial=base(seed),seed=seed,arm=arm,weights_sha256=sha(path),targets=sha(home/"targets-verified.json"),initial_sha=sha(init),registered=sha(REG)))
def grid():
    gpu=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(set(gpu))!=16 or socket.gethostname() not in ("dlch36bkb1sl1c3u-master-0","dlc1y655hnd6ohva-master-0") or not os.environ.get("COMPUTE_POOL_TASK"):raise ValueError("Unbound formal fit")
    jobs=[(arm,s) for arm in ARMS for s in SEEDS]
    def run(v):
        i,(a,s)=v;subprocess.run([sys.executable,"-Bu",__file__,"fit","--arm",a,"--seed",str(s)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu[i],OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"),check=True)
    with ThreadPoolExecutor(16) as e:list(e.map(run,enumerate(jobs)))
    write(OUT/"trained/complete.json",dict(registered=sha(REG),weights={f"{a}-{s}":sha(OUT/"trained"/f"{a}-{s}/weights.pt") for a,s in jobs}))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("features","native","targets","fit","grid"));p.add_argument("--small",action="store_true");p.add_argument("--arm",choices=ARMS,default="g2-projected");p.add_argument("--seed",type=int,default=SEEDS[0]);p.add_argument("--protocol",choices=("v1","v2"));a=p.parse_args()
    if a.action=="features":features(a.small)
    elif a.action=="native":native(a.protocol,a.small)
    elif a.action=="targets":targets(a.small)
    elif a.action=="grid":grid()
    else:fit(a.arm,a.seed,a.small)
