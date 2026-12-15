"""Export actual candidate menus, hidden context and signed source rosters from frozen models."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from menu import Menu,NAMES,TASK,sha
sys.path.insert(0,str(TASK/"src/edge_proposals"))
from full_eval import external_observation
from features import bound_train,past_state
from source import TRAIN
from train import atomic_file,json_file

ROOT=TASK/"runtime/edge-evening"
N={"fit":12288,"design":3072,"confirm":6895,"TEST":12146,"NAVHARD":5912}


def plan_rows(tokens,recordings,n):
    if len(tokens)<=n:return np.arange(len(tokens))
    keys=np.array([hashlib.sha256(("c4-evening-271089:"+t).encode()).hexdigest() for t in tokens])
    grouped={}
    for i in np.argsort(keys):grouped.setdefault(recordings[i],[]).append(i)
    chosen=[]
    for r in range(max(map(len,grouped.values()))):
        chosen.extend(sorted((ids[r] for ids in grouped.values() if len(ids)>r),key=lambda i:keys[i]))
        if len(chosen)>=n:break
    return np.sort(np.asarray(chosen[:n]))


def inputs(split):
    if split in ("TEST","NAVHARD"):
        if not (ROOT/"frozen-policy.json").is_file():raise ValueError("Design choice must precede external exports")
        m,aux,binding=external_observation("sft-g2",split)
        return m,aux,binding,np.arange(len(aux))
    lock=ROOT/"frozen-policy.json" if split=="confirm" else None
    m,ind,_,binding=bound_train("sft-g2",split,lock)
    groups=np.load(TRAIN/"session.npy",mmap_mode="r")[ind].astype(str)
    return m,past_state(ind),binding,plan_rows(m.tokens,groups,N[split])


def arrays(path,**values):
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_file(path,lambda f:np.savez(f,**values))


def apart(split,k,smoke):
    if torch.cuda.device_count()!=1:raise ValueError("One allocated accelerator required per exporter")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    m,aux,binding,roster=inputs(split)
    chosen=roster[:8] if smoke else np.array_split(roster,16)[k]
    home=ROOT/("smoke-menu" if smoke else "menu")/split;where=home/f"part-{k:02}.npz"
    receipt=where.with_suffix(".json")
    heads=Menu().to("cuda").eval()
    if receipt.is_file():
        prior=__import__("json").loads(receipt.read_bytes())
        if prior["sha256"]!=sha(where) or prior["weights"]!=heads.digests or prior["binding"]!=binding:raise ValueError("Invalid prior native export")
        return
    plans=[];contexts=[]
    for start in range(0,len(chosen),24):
        ix=chosen[start:start+24];x=m.gather(ix);past=torch.from_numpy(aux[ix])
        p,c=heads(x["z"].cuda(),x["query"].cuda(),past.cuda())
        plans.append(p.float().cpu().numpy());contexts.append(c.float().cpu().numpy())
    p=np.concatenate(plans);c=np.concatenate(contexts)
    if not np.isfinite(p).all() or not np.isfinite(c).all():raise ValueError("Nonfinite menu")
    diagnostics={}
    if smoke:
        h=Menu();x=m.gather(chosen);r,ctx=h(x['z'],x['query'],torch.from_numpy(aux[chosen]))
        xy=np.linalg.norm(p[:,:,:,:2]-r.numpy()[:,:,:,:2],axis=-1).max(-1)
        diagnostics={"per_arm_max_planar_deviation_m":dict(zip(NAMES,xy.max(0).tolist())),"feature_max_abs":float(np.abs(c-ctx.numpy()).max())}
        if xy.max()>0.03 or diagnostics["feature_max_abs"]>.02:raise ValueError(f"DSW CPU/PPU head parity failed: {diagnostics}")
    arrays(where,tokens=m.tokens[chosen].astype(str),poses=p,context=c,rows=chosen)
    json_file(receipt,dict(sha256=sha(where),rows=len(p),binding=binding,weights=heads.digests,device=torch.cuda.get_device_properties(0).name,engineering=diagnostics))


def pack(split,smoke):
    m,_,bind,chosen=inputs(split);root=ROOT/("smoke-menu" if smoke else "menu")/split
    entries=[root/f"part-{k:02}.npz" for k in range(1 if smoke else 16)]
    rows=[];poses=[];tokens=[];contexts=[];refs={}
    import json
    for p in entries:
        receipt=json.loads(p.with_suffix(".json").read_bytes())
        if sha(p)!=receipt["sha256"] or receipt["binding"]!=bind:raise ValueError("Corrupt candidate partition")
        refs[p.name]=receipt["sha256"]
        with np.load(p) as z:
            rows.append(z["rows"]);poses.append(z["poses"]);tokens.append(z["tokens"]);contexts.append(z["context"])
    ids=np.concatenate(rows);p=np.concatenate(poses);tok=np.concatenate(tokens);ctx=np.concatenate(contexts)
    if not np.array_equal(ids,chosen[:8] if smoke else chosen) or not np.array_equal(tok,m.tokens[ids]):raise ValueError("Changed causal observation ordering")
    cmd=root/"commands.npz";x=root/"context.npy"
    arrays(cmd,tokens=tok,candidate_ids=np.broadcast_to(np.arange(len(NAMES),dtype=np.int32),(len(tok),len(NAMES))),poses=p)
    atomic_file(x,lambda f:np.save(f,ctx,allow_pickle=False))
    json_file(root/"complete.json",dict(arms=list(NAMES),rows=len(tok),binding=bind,weights=receipt["weights"],parts=refs,commands_sha256=sha(cmd),context_sha256=sha(x)))


def grid(split):
    from socket import gethostname
    devices=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if gethostname() not in ("dlch36bkb1sl1c3u-master-0","dlc1y655hnd6ohva-master-0") or len(set(devices))!=16 or not os.environ.get("COMPUTE_POOL_TASK"):raise ValueError("Expected a bound real 16-PPU job")
    def run(k):
        subprocess.run([sys.executable,"-Bu",__file__,"part",split,"--part",str(k)],
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[k],OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"),check=True)
    with ThreadPoolExecutor(max_workers=16) as workers:list(workers.map(run,range(16)))
    pack(split,False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["smoke","part","grid"]);p.add_argument("split",choices=N);p.add_argument("--part",type=int,default=0);a=p.parse_args();torch.set_num_threads(1)
    if a.action=="smoke":apart(a.split,0,True);pack(a.split,True)
    elif a.action=="part":apart(a.split,a.part,False)
    else:grid(a.split)
