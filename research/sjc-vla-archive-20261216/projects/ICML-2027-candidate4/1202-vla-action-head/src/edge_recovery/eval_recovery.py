"""Verify feature-conditional responses to source perturbations and use standard driving tests."""
import argparse
import numpy as np
import torch
from pathlib import Path
from train_recovery import ARMS,SEEDS,REG,ROOT,read,sha,write,TrajectoryHead
import eval_expert as common
from menu import mean_pose

common.OUT=ROOT;common.SEEDS=SEEDS;common.ARMS=ARMS;common.REG=REG
common.NAMES=("baseline-mean",*(a+"-mean" for a in ARMS),*(f"{a}-{s}" for a in ARMS for s in SEEDS))
def select():
    d=ROOT/"evaluations/design";scores={v:read(d/(v+"-verified.json"))["means"] for v in ("v1","v2")}
    champ=max(("baseline-mean",*(a+"-mean" for a in ARMS)),key=lambda k:min(scores["v1"][k]-94,scores["v2"][k]-92))
    names=list(dict.fromkeys([champ,"baseline-mean",*(a+"-mean" for a in ARMS),*(f"live-expert-recovery-{s}" for s in SEEDS)]))
    f=ROOT/"frozen-policy.json";j=dict(status="FULL_DESIGN_FROZEN_FOR_CONFIRMATION",rows=3072,single_nomination=champ,transfer_nomination="live-expert-recovery-mean",
        nominees={"fixed":"baseline-mean","absolute":"copy-clean-label-mean","demonstration":"recorded-recovery-mean","no-new-observation":"repeat-clean-mean",
                  "response":"live-expert-recovery-mean"},formal_arms=names,design=scores,registered=sha(REG),trained=sha(ROOT/"trained/complete.json"))
    if f.is_file() and read(f)!=j:raise ValueError("Source nomination changed")
    write(f,j);plugin=Path(__file__).with_name("source_program.py")
    for k in names:
        path=ROOT/"policies"/k/"policy.json";write(path,dict(name=k,weights={str(p):sha(p) for p in common.paths(k)},frozen=sha(f)))
        write(path.with_name("hug-entry.json"),dict(kind="custom",method=k,weights=str(path),weights_sha256=sha(path),plugin=str(plugin),plugin_sha256=sha(plugin)))
    print(champ,flush=True)

def response(role):
    lock=ROOT/"frozen-policy.json";signed=read(lock)
    home=ROOT/"captures"/role;proof=read(home/"complete.json");rows=read(ROOT/"rosters"/(role+".json"))
    if len(rows)!=512 or proof["roster"]!=sha(ROOT/"rosters"/(role+".json")) or proof["registered"]!=sha(REG):raise ValueError("Unexpected held-out source state pairs")
    for k in ("z","q","aux","gt","expert"):
        if sha(home/(k+".npy"))!=proof["files"][k]:raise ValueError("Source observation pair changed")
    z=np.load(home/"z.npy",mmap_mode="r");q=np.load(home/"q.npy",mmap_mode="r");u=np.load(home/"aux.npy",mmap_mode="r")
    gt=np.load(home/"gt.npy");y=np.load(home/"expert.npy")
    metrics=("clean_teacher_ADE","recovery_teacher_ADE","relative_command_response_error","recovery_demonstration_ADE")
    rg,ix,cnt=np.unique([r["recording"] for r in rows],return_inverse=True,return_counts=True)
    draws=np.random.default_rng(271191).multinomial(len(rg),np.full(len(rg),1/len(rg)),size=10000);measures={}
    torch.set_num_threads(5);raw={}
    def ADE(x):return np.linalg.norm(x[...,:2],axis=-1).mean(-1)
    for arm in ["baseline-mean",*(a+"-mean" for a in ARMS)]:
        heads=[]
        for w in common.paths(arm):
            if sha(w)!=read(w.with_name("complete.json"))["weights_sha256"]:raise ValueError("Modified model")
            m=TrajectoryHead(192);m.load_state_dict(torch.load(w,weights_only=True,map_location="cpu"));heads.append(m.eval())
        chunks=[]
        with torch.inference_mode():
            for st in range(0,len(rows),32):
                a,b,aux=[torch.from_numpy(np.array(v[st:st+32],copy=True)).flatten(0,1) for v in (z,q,u)]
                p=mean_pose(torch.stack([h(a.view(torch.bfloat16),b.view(torch.bfloat16),aux) for h in heads],1),1)
                chunks.append(p.reshape(-1,2,8,3).numpy())
        plan=np.concatenate(chunks)
        raw[arm]=np.stack([ADE(plan[:,0]-y[:,0]),ADE(plan[:,1]-y[:,1]),ADE((plan[:,1]-plan[:,0])-(y[:,1]-y[:,0])),ADE(plan[:,1]-gt[:,1])],1)
        measures[arm]=dict(zip(metrics,raw[arm].mean(0).tolist()))
    pairs={}
    for b in raw:
        if b=="live-expert-recovery-mean":continue
        delta=raw["live-expert-recovery-mean"]-raw[b];sums=np.stack([np.bincount(ix,weights=x) for x in delta.T],axis=1)
        ci=np.quantile((draws@sums)/(draws@cnt)[:,None],[.025,.975],axis=0).T
        pairs[b]={m:dict(diff=float(a),ci95=c.tolist()) for m,a,c in zip(metrics,delta.mean(0),ci,strict=True)}
    write(ROOT/("response-"+role+".json"),dict(rows=len(rows),recordings=len(rg),scores_m=measures,live_minus_control=pairs,
            expert_mean_observed_response_m=float(ADE(y[:,1]-y[:,0]).mean()),source=sha(home/"complete.json"),frozen=sha(lock)))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("op",choices=("predict","choose","response","panel","score","stats"));p.add_argument("split",choices=("design","confirm","TEST","NAVHARD"));p.add_argument("--protocol",choices=("v1","v2","navhard"));a=p.parse_args()
    if a.op=="choose":select()
    elif a.op=="response":response(a.split)
    else:common.run(a.op,a.split,a.protocol)
