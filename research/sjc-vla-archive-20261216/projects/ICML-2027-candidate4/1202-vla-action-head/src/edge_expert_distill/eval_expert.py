"""Evaluate the paired teacher identity by projection design on B, C and complete native protocols."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from train_expert import ARMS,SEEDS,OUT,T,REG,base,read,sha,write,arrays,TrajectoryHead,atomic_file
from capture import inputs
from features import bound_train,past_state
from full_eval import external_observation
from menu import mean_pose
NAMES=("baseline-mean",*(a+"-mean" for a in ARMS),*(f"{a}-{s}" for a in ARMS for s in SEEDS))
def paths(n):
    if n=="baseline-mean":return [T/f"runtime/edge-full-controls/trained-v1/sft-g2/drivor-v1-{s}/weights.pt" for s in (270991,270992)]
    a,part=n.rsplit("-",1);seeds=SEEDS if part=="mean" else [int(part)]
    return [OUT/f"trained/{a}-{s}/weights.pt" for s in seeds]
def predict(split):
    if split=="design":
        m,aux,b,idx=inputs(split);names=NAMES
    elif split=="confirm":
        names=read(OUT/"frozen-policy.json")["formal_arms"];m,rows,_,b=bound_train("sft-g2",split,OUT/"frozen-policy.json");aux=past_state(rows);idx=np.arange(len(aux))
    else:
        names=read(OUT/"frozen-policy.json")["formal_arms"];m,aux,b=external_observation("sft-g2",split);idx=np.arange(len(aux))
    torch.set_num_threads(5);files={p for n in names for p in paths(n)};net={}
    for p in files:
        if sha(p)!=read(p.with_name("complete.json"))["weights_sha256"]:raise ValueError("Changed G2 source student")
        model=TrajectoryHead(192);model.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"));net[p]=model.eval()
    pred={k:[] for k in names}
    with torch.inference_mode():
        for st in range(0,len(idx),64):
            i=idx[st:st+64];z=m.gather(i);u=torch.from_numpy(aux[i]);d={p:n(z["z"],z["query"],u) for p,n in net.items()}
            for k in names:
                ps=paths(k);v=d[ps[0]] if len(ps)==1 else mean_pose(torch.stack([d[p] for p in ps],1),1)
                pred[k].append(v.numpy())
    pred={k:np.concatenate(t) for k,t in pred.items()};token=m.tokens[idx].astype(str)
    if any(p.shape!=(len(token),8,3) or not np.isfinite(p).all() for p in pred.values()):raise ValueError("Invalid trainee output")
    internal=split in ("design","confirm");root=OUT/("evaluations" if internal else "official")/split;root.mkdir(parents=True,exist_ok=True)
    if internal:
        cmd=root/"commands.npz";arrays(cmd,tokens=token,poses=np.stack(list(pred.values()),1),candidate_ids=np.broadcast_to(np.arange(len(names)),(len(token),len(names))))
        write(root/"exports.json",dict(names=names,rows=len(token),commands=sha(cmd),source=b))
    else:
        files={}
        for k,p in pred.items():
            f=root/(k+".json");buff=json.dumps(dict(zip(token.tolist(),p.tolist(),strict=True)),separators=(",",":"),allow_nan=False).encode()
            atomic_file(f,lambda s:s.write(buff));files[k]=sha(f)
        write(root/"exports.json",dict(rows=len(token),bound=sha(OUT/"frozen-policy.json"),aliases={k:k for k in files},files=files))
def choose():
    home=OUT/"evaluations/design";m={v:read(home/(v+"-verified.json"))["means"] for v in ("v1","v2")}
    choice=max(("baseline-mean",*(a+"-mean" for a in ARMS)),key=lambda k:min(m["v1"][k]-94,m["v2"][k]-92))
    named=list(dict.fromkeys([choice,"baseline-mean",*(a+"-mean" for a in ARMS),*(f"g2-projected-{s}" for s in SEEDS)]))
    lock=OUT/"frozen-policy.json";data=dict(status="FULL_DESIGN_FROZEN_FOR_CONFIRMATION",rows=3072,registered=sha(REG),training=sha(OUT/"trained/complete.json"),
        single_nomination=choice,transfer_nomination="g2-projected-mean",nominees={"fixed":"baseline-mean","absolute":"g2-plain-mean","control":"drivor-plain-mean",
        "source":"g2-projected-mean","other-projected":"drivor-projected-mean"},formal_arms=named,design=m)
    if lock.is_file() and read(lock)!=data:raise ValueError("Cannot change the source B choice")
    write(lock,data)
    for k in named:
        dest=OUT/"policies"/k;w=dest/"policy.json";write(w,dict(name=k,frozen=sha(lock),weights={str(p):sha(p) for p in paths(k)}))
        plugin=Path(__file__).with_name("deploy.py");write(dest/"hug-entry.json",dict(kind="custom",method=k,weights=str(w),weights_sha256=sha(w),plugin=str(plugin),plugin_sha256=sha(plugin)))
    print(choice,{a:m["v2"][a+"-mean"] for a in ARMS})
def run(action,split,v):
    if action=="predict":predict(split)
    elif action=="choose":choose()
    elif action=="panel":
        import compact_eval
        compact_eval.ROOT=OUT;compact_eval.panel(split,v,30)
    else:
        import official
        official.ROOT=OUT
        if action=="score":official.score(split,v)
        else:official.summarize(split)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("predict","choose","panel","score","stats"));p.add_argument("split",choices=("design","confirm","TEST","NAVHARD"))
    p.add_argument("--protocol",choices=("v1","v2","navhard"));a=p.parse_args();run(a.action,a.split,a.protocol)
