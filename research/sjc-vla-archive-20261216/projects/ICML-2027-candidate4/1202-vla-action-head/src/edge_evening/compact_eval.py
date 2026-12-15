"""Test the matched direct distillations on the same source-development and native splits."""
import argparse
from pathlib import Path
import json
import subprocess
import sys
import os
from tempfile import TemporaryDirectory
import numpy as np
import torch

from feasible import TASK,ROOT,CONTRACT,ARMS,INITIAL,read,sha,json_file,atomic_file,TrajectoryHead
from menu import mean_pose
from capture import inputs,arrays
from features import bound_train,past_state
from full_eval import external_observation
from advantage import store

FIXED=["baseline-"+str(s) for s in INITIAL]+["baseline-mean"]
MEANS=[a+"-mean" for a in ARMS]
ALL=FIXED+[f"{a}-{s}" for a in ARMS for s in INITIAL]+MEANS

def frozen():return read(ROOT/"frozen-policy.json")

def weights(name):
    arm,who=name.rsplit("-",1)
    if arm=="baseline":return TASK/f"runtime/edge-full-controls/trained-v1/sft-g2/drivor-v1-{who}/weights.pt"
    return ROOT/"trained"/name/"weights.pt"

def load_network(name):
    w=weights(name);sig=read(w.with_name("complete.json"))
    if sig["weights_sha256"]!=sha(w):raise ValueError("Frozen direct head changed")
    m=TrajectoryHead(192);m.load_state_dict(torch.load(w,map_location="cpu",weights_only=True));return m.eval()

def predict(split):
    torch.set_num_threads(6)
    ex=read(ROOT/"trained/complete.json")
    if ex["registered"]!=sha(CONTRACT):raise ValueError("Training registration changed")
    if split=="design":
        m,aux,b,ind=inputs("design");named=ALL
    elif split=="confirm":
        m,rows,_,b=bound_train("sft-g2","confirm",ROOT/"frozen-policy.json");aux=past_state(rows);ind=np.arange(len(aux));named=frozen()["formal_arms"]
    else:
        m,aux,b=external_observation("sft-g2",split);ind=np.arange(len(aux));named=frozen()["formal_arms"]
    req=set(k for k in named if not k.endswith("-mean"))
    for k in named:
        if k.endswith("-mean"):req.update(k[:-4]+str(s) for s in INITIAL)
    nets={k:load_network(k) for k in sorted(req)};rec={n:[] for n in named}
    with torch.inference_mode():
        for st in range(0,len(ind),48):
            ii=ind[st:st+48];x=m.gather(ii);u=torch.from_numpy(aux[ii]);prs={k:v(x["z"],x["query"],u) for k,v in nets.items()}
            for k in named:
                y=mean_pose(torch.stack([prs[k[:-4]+str(s)] for s in INITIAL],1),1) if k.endswith("-mean") else prs[k]
                rec[k].append(y.numpy())
    t=m.tokens[ind];n=len(t);root=ROOT/("evaluations" if split in ("design","confirm") else "official")/split;root.mkdir(parents=True,exist_ok=True)
    stacked=np.stack([np.concatenate(rec[k]) for k in named],axis=1)
    if stacked.shape!=(n,len(named),8,3) or not np.isfinite(stacked).all():raise ValueError("Invalid deployed predictions")
    if split in ("design","confirm"):
        path=root/"commands.npz";arrays(path,tokens=t,candidate_ids=np.broadcast_to(np.arange(len(named)),(n,len(named))),poses=stacked)
        store(root/"exports.json",dict(names=named,rows=n,source=b,commands=sha(path),weights=sha(ROOT/"trained/complete.json")))
    else:
        hashes={}
        for j,k in enumerate(named):
            path=root/(k+".json");data=json.dumps(dict(zip(t.tolist(),stacked[:,j].tolist(),strict=True)),allow_nan=False,separators=(",",":")).encode()
            atomic_file(path,lambda f:f.write(data));hashes[k]=sha(path)
        store(root/"exports.json",dict(files=hashes,aliases={k:k for k in hashes},rows=n,bound=sha(ROOT/"frozen-policy.json")))

def panel(split,v,workers):
    root=ROOT/"evaluations"/split;e=read(root/"exports.json");cmd=root/"commands.npz"
    if e["commands"]!=sha(cmd):raise ValueError("Exported physical commands changed")
    dst=root/("native-"+v)
    if not (dst/"complete.json").exists():
        with TemporaryDirectory(dir=root) as tmp:
            staged=Path(tmp)/"native"
            subprocess.run([sys.executable,"-Bu",str(TASK/"src/score_candidates.py"),"--split","TRAIN","--protocol",v,"--workers",str(workers),
                "--input",str(cmd),"--output",str(staged),"--batch-size","48","--verify-per-scene","1"],
                env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"),check=True)
            staged.rename(dst)
    r=read(dst/"complete.json")
    if r["input_sha256"]!=e["commands"] or r["verified"]!=e["rows"] or sha(dst/"metrics.npy")!=r["files_sha256"]["metrics.npy"]:raise ValueError("Native panel mismatch")
    y=np.load(dst/"metrics.npy")[:,:,r["metric_names"].index("score" if v=="v1" else "score_no_ec")]
    store(root/(v+"-verified.json"),dict(means=dict(zip(e["names"],(100*y.mean(0)).tolist(),strict=True)),rows=len(y),execution=sha(dst/"complete.json")))

def choose():
    home=ROOT/"evaluations/design"
    m={v:read(home/(v+"-verified.json"))["means"] for v in ("v1","v2")}
    metric=lambda k:min(m["v1"][k]-94,m["v2"][k]-92)
    method=max(ARMS,key=lambda a:min(sum(m["v1"][a+"-"+str(i)] for i in INITIAL)/2-94,sum(m["v2"][a+"-"+str(i)] for i in INITIAL)/2-92))
    champ=max(MEANS+["baseline-mean"],key=metric)
    force=["feasible-demo-mean","feasible-drivor-mean","feasible-soft-mean","continue-drivor-mean","soft-winner-mean","nearest-demo-mean","native-winner-mean"]
    names=list(dict.fromkeys([champ,method+"-mean",*FIXED,*force,*[method+"-"+str(s) for s in INITIAL]]))
    doc=dict(status="FULL_DESIGN_FROZEN_FOR_CONFIRMATION",method=method,single_nomination=champ,transfer_nomination="feasible-demo-mean",
             nominees={"fixed":"baseline-mean","ordinary":"continue-drivor-mean","matched":"feasible-soft-mean"},formal_arms=names,rows=3072,design=m,
             targets=sha(ROOT/"targets/complete.json"),fitted=sha(ROOT/"trained/complete.json"),registered=sha(CONTRACT))
    dest=ROOT/"frozen-policy.json"
    if dest.exists() and read(dest)!=doc:raise ValueError("Cannot change compact model nomination")
    store(dest,doc)
    for n in names:
        if not n.endswith("-mean"):continue
        folder=ROOT/"policies"/n;man=folder/"policy.json";wts=[weights(n[:-4]+str(i)) for i in INITIAL]
        store(man,dict(name=n,files={str(w):sha(w) for w in wts},frozen=sha(dest)))
        plugin=Path(__file__).with_name("compact_deploy.py")
        store(folder/"hug-entry.json",dict(kind="custom",method=n,weights=str(man),weights_sha256=sha(man),plugin=str(plugin),plugin_sha256=sha(plugin)))
    print(champ,method,[(k,round(m["v1"][k],3),round(m["v2"][k],3)) for k in [champ,*force]],flush=True)

if __name__=="__main__":
    pp=argparse.ArgumentParser(description=__doc__);pp.add_argument("action",choices=["predict","panel","choose"]);pp.add_argument("split",choices=["design","confirm","TEST","NAVHARD"]);pp.add_argument("--protocol",choices=["v1","v2"]);pp.add_argument("--workers",type=int,default=30);a=pp.parse_args()
    if a.action=="predict":predict(a.split)
    elif a.action=="panel":panel(a.split,a.protocol,a.workers)
    else:choose()
