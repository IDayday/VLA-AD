"""Evaluate the corrected perturbation-trained agent with independent, shuffleable requests."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
import numpy as np
from credit_inertia_agentinput_export import load_request,requests
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha

OUT=ROOT/"evidence/resume-1204/augmented-api"
REFERENCE=ROOT/"evidence/resume-1204/augmented-unknown/predictions/am-joint-synthetic_both-request.npz"
SPEC=ROOT/"notes/augmented-four-frame-api.md"


def panel(scope):
    rows=requests("NAVHARD")
    if scope=="full":
        return rows
    inventory=read(ROOT/"evidence/resume-1204/chainflow-unknown/command-inventory.json")["panels"]["NAVHARD"]["commands_by_token"]
    buckets={}
    for row in rows:
        key=(bool(row.get("synthetic")),inventory[row["token"]][-1]=="unknown")
        buckets.setdefault(key,[]).append(row)
    for group in buckets.values():
        group.sort(key=lambda r:hashlib.sha256(("augmented-api-1204/"+r["token"]).encode()).digest())
    n=2 if scope=="dsw" else 24
    return [row for key in sorted(buckets) for row in buckets[key][:n]]


def rank(scope,rank,world):
    sys.path.insert(0,str(ROOT/"cache/vlm-deps"))
    import torch
    from augmented_driving_agent import PerturbationFourFrameAgent
    folder=OUT/scope
    rows=panel(scope)
    copies=2 if scope=="gate" else 1
    partition=world//copies
    group=(rank%partition + (7 if rank>=partition and copies==2 else 0))%partition
    indexes=np.array_split(np.arange(len(rows)),partition)[group]
    if rank>=partition:indexes=indexes[::-1]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    agent=PerturbationFourFrameAgent(runtime=folder/f"runtime-{rank:02d}")
    agent.initialize()
    expected=sha(ROOT/"src/augmented_driving_agent.py")
    target=folder/f"rank-{rank:02d}.npz"
    receipt=target.with_suffix(".json")
    if receipt.exists():
        x=read(receipt)
        if x["model_source"]!=expected or x["sha256"]!=sha(target) or x["spec"]!=sha(SPEC):
            raise ValueError("Previous worker belongs to another implementation")
        return
    poses=[];tokens=[]
    for i in indexes:
        row=rows[int(i)]
        data,_=load_request(row)
        traj=agent.compute_trajectory(data)
        p=traj.poses.astype(np.float32)
        if p.shape!=(40,3) or traj.trajectory_sampling.interval_length!=.1 or not np.isfinite(p).all():
            raise ValueError("Malformed agent trajectory")
        tokens.append(row["token"]);poses.append(p)
    tmp=target.with_suffix(".pending.npz")
    np.savez_compressed(tmp,token=tokens,poses=poses);tmp.replace(target)
    atomic_json(receipt,{"status":"PASS","rows":len(tokens),"sha256":sha(target),"model_source":expected,
                        "spec":sha(SPEC),"device":torch.cuda.get_device_name(0),"peak_bytes":torch.cuda.max_memory_allocated(0)})


def launch(scope):
    folder=OUT/scope;folder.mkdir(parents=True,exist_ok=True)
    devices=os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")
    if scope=="dsw":devices=devices[:1]
    elif len(set(devices))!=16 or len(devices)!=16:raise ValueError("Use all 16 authorized devices")
    world=1 if scope=="dsw" else 32
    jobs=[];start=monotonic()
    for i in range(world):
        log=(folder/f"worker-{i:02d}.log").open("a")
        p=subprocess.Popen([sys.executable,"-B","-u",__file__,scope,"--rank",str(i),"--world",str(world)],
                           env={**os.environ,"CUDA_VISIBLE_DEVICES":devices[i%len(devices)]},stdout=log,stderr=subprocess.STDOUT)
        jobs.append((p,log))
    codes=[]
    for p,log in jobs:codes.append(p.wait());log.close()
    if any(codes):raise RuntimeError(f"One or more independent workers failed {codes}")
    received={};counts={}
    for i in range(world):
        f=folder/f"rank-{i:02d}.npz";doc=read(f.with_suffix(".json"))
        if doc["sha256"]!=sha(f):raise ValueError("Changed independent predictions")
        with np.load(f) as z:
            for t,p in zip(z["token"],z["poses"],strict=True):
                if t in received:np.testing.assert_array_equal(p,received[t])
                received[t]=p.copy();counts[t]=counts.get(t,0)+1
    tokens=[r["token"] for r in panel(scope)]
    if set(received)!=set(tokens) or set(counts.values())!={2 if scope=="gate" else 1}:
        raise ValueError("Incomplete or duplicated inputs")
    poses=np.stack([received[t] for t in tokens])
    with np.load(REFERENCE) as z:
        index={t:i for i,t in enumerate(z["token"])}
        equal=np.equal(poses,z["poses"][[index[t] for t in tokens]]).all(axis=(1,2))
    out=folder/"agent.npz"
    np.savez_compressed(out,token=tokens,poses=poses)
    manifest=folder/"policies.json"
    atomic_json(manifest,{"policies":[{"name":"augmented-api","path":str(out),"interval":.1}]})
    atomic_json(folder/"PASS.json",{"status":"PASS","scope":scope,"requests":len(tokens),"calls":sum(counts.values()),
              "predictions":sha(out),"manifest":sha(manifest),"model":sha(ROOT/"src/augmented_driving_agent.py"),
              "comparison":sha(REFERENCE),"exact_physical_matches":int(equal.sum()),
              "different_tokens":np.asarray(tokens)[~equal].tolist(),"wall_s":monotonic()-start})
    print(scope,len(tokens),int(equal.sum()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scope",choices=("dsw","gate","full"))
    p.add_argument("--rank",type=int);p.add_argument("--world",type=int)
    a=p.parse_args()
    if a.rank is None:launch(a.scope)
    else:rank(a.scope,a.rank,a.world)
