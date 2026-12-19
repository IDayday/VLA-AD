"""Fresh one-request/one-plan replicates. Model selection is independent of scoring.
Use separate invocations for generation and V1 scoring, enabling CPU workers after CUDA.
"""
import argparse
from pathlib import Path
from unittest.mock import patch
import json
import re
import numpy as np
from audit_cache import require, check_scores
from swap_router import digest

KEYS = (701,709,719,727)   # launch independently of control, solo, coverage and value keys


def generate(out, specs):
    import torch
    import curve
    from intent_model import create, route, request
    tokens,parts = curve.cohort()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    names,sha,plans,choices=[],[],[],[]
    for spec in specs:
        name,arm,file=spec.split(":",2)
        require(re.fullmatch(r"[A-Za-z0-9_-]+",name) and name not in names,"model name")
        require(arm in ("D0","D10","B","A","C"),"unexpected arm")
        model=create(arm,"stage2")
        obj=torch.load(file,weights_only=False,map_location="cpu")
        model.load_state_dict({k.removeprefix("agent."):v for k,v in obj["state_dict"].items()},
                              strict=True)
        del obj
        model.cuda().eval()
        p,zlist=[],[]
        with torch.inference_mode():
            for j,(i,fold,_) in enumerate(parts):
                token=str(tokens[i])
                x=curve.read(i,token)
                h=model.action_head
                z=route(model,x).argmax(1) if hasattr(h,"route") else None
                zlist.append(int(z.item()) if z is not None else -1)
                traj=[]
                for key in KEYS:
                    a=curve.rng(token,key,"value-eval").standard_normal((6,1,8,3))
                    eps=torch.as_tensor(a,dtype=torch.float32,device="cuda")
                    draws=iter(eps[1:].unbind(0))
                    with request(z), patch.object(
                        torch,"randn_like",side_effect=lambda val:next(draws).clone()
                    ) as hook:
                        y=h.get_action(x["last_hidden_state"],curve.inputs(x),
                                       init_actions=eps[0].clone()).pred_traj
                    require(hook.call_count==5 and y.shape==(1,8,3),"changed sampling path")
                    traj.append(y[0].cpu().numpy())
                p.append(traj)
                if (j+1)%128==0:
                    print(name,j+1,flush=True)
        names.append(name)
        sha.append(digest(Path(file)))
        choices.append(zlist)
        plans.append(p)
        del model,h
    plans=np.asarray(plans)
    require(np.isfinite(plans).all(),"invalid plan")
    with out.open("xb") as f:
        np.savez(f,parts=parts,keys=KEYS,plans=plans,choices=choices,
                 names=names,sha=sha,tokens=tokens[np.asarray(parts)[:,0]])


def aggregate(s, ok, y, z, names, groups):
    # Model x scene x independent key, bootstrapping entire source logs together.
    check_scores(s,ok)
    require(s.shape[:-1]==ok.shape==y.shape and ok.shape[:2]==z.shape,"shape mismatch")
    g=np.unique(groups,return_inverse=True)[1].ravel()
    n=g.max().item()+1
    draws=np.random.default_rng(1957).integers(n,size=(10000,n))
    def ci(x):
        a=np.bincount(g,weights=x.mean(1))/np.bincount(g)
        return [float(a.mean()),*np.quantile(a[draws].mean(1),[.025,.975]).tolist()]
    r={"logs":n,"scenes":len(g),"key_count":ok.shape[-1],"models":{}}
    old={}
    all_values=[]
    for i,name in enumerate(names):
        p=s[i,...,0]
        f=ok[i].astype(bool)
        a=dict(PDMS=p,F=f,R=p*f,NC=s[i,...,1],DAC=s[i,...,2],progress=s[i,...,3],
               TTC=s[i,...,4],pass90=f&(p>=.9),pass_below80=f&(p<.8),slow=y[i]==0)
        if (z[i]>=0).all():
            a.update(hit=(y[i]==z[i,:,None]),feasible_hit=f&(y[i]==z[i,:,None]))
        if i==0:
            old=a
        entry=dict(level={k:ci(v) for k,v in a.items()},
                   pdms_by_key=[ci(p[:,[k]])[0] for k in range(p.shape[1])])
        if i:
            entry["vs_first"]={k:ci(v.astype(float)-old[k]) for k,v in a.items() if k in old}
            entry["lost_F"]=ci(old["F"]&~f)
            entry["gained_F"]=ci(~old["F"]&f)
            if (z[0]>=0).all() and (z[i]>=0).all():
                entry["switch"]=ci((z[i]!=z[0])[:,None])
        r["models"][str(name)]=entry
        all_values.append(a)
    for label in ("B","D10","D0hr"):
        if label not in names or label==names[0]:
            continue
        j=list(names).index(label)
        base=all_values[j]
        for i,name in enumerate(names):
            if i==j:
                continue
            a=all_values[i]
            diffs={k:ci(a[k].astype(float)-base[k]) for k in a if k in base}
            diffs["lost_F"]=ci(base["F"]&~a["F"])
            diffs["gained_F"]=ci(~base["F"]&a["F"])
            if (z[j]>=0).all() and (z[i]>=0).all():
                diffs["switch"]=ci((z[i]!=z[j])[:,None])
            r["models"][str(name)]["vs_"+label]=diffs
    return r


def score(src,out,workers):
    import multiprocessing as mp
    import score_curve as sc
    with np.load(src,allow_pickle=False) as f:
        data=dict(f)
    parts=data["parts"]
    ids,fold,turn=parts.T
    p,names=data["plans"],data["names"]
    split=np.load(sc.root/"design/split.npy")
    require((ids>=0).all() and (ids<len(split)).all() and (split[ids]==1).all()
            and len(np.unique(ids))==len(ids),"invalid held-out ids")
    require(not set(sc.group[split==0]) & set(sc.group[split==1]),"log overlap")
    np.testing.assert_array_equal(data["keys"],KEYS)
    np.testing.assert_array_equal(data["tokens"],[sc.rows[i]["token"] for i in ids])
    require(p.shape==(len(names),len(ids),len(KEYS),8,3),"wrong plan shape")
    merged=p.transpose(1,0,2,3,4).reshape(len(ids),-1,8,3)
    with mp.get_context("fork").Pool(workers,initializer=sc.replay.init) as pool:
        replay=pool.map(sc.work,zip(ids,merged),chunksize=2)
    def unpack(k):
        v=np.stack([a[k] for a in replay])
        return v.reshape(len(ids),len(names),len(KEYS),*v.shape[2:]).swapaxes(0,1)
    s,ok,y=map(unpack,range(3))
    report=dict(keys=KEYS,checkpoint=dict(zip(names.tolist(),data["sha"].tolist())),
                baseline=str(names[0]), unit="0..1, mean and source-log paired 95% interval")
    for a,b,n,tag in [(1,0,128,"dev"),(1,1,64,"dev_turn"),(2,0,256,"natural"),(2,1,64,"turn")]:
        mask=(fold==a)&(turn==b)
        require(mask.sum()==n,"cohort size")
        report[tag]=aggregate(s[:,mask],ok[:,mask],y[:,mask],data["choices"][:,mask],
                              names,sc.group[ids[mask]])
    with out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


def test():
    s=np.ones((3,4,4,7))
    s[1,0,:,0]=s[1,0,:,1]=0
    s[2,1,:2,6]=0
    f=(s[...,[1,2,4,5,6]]>=.999999).all(-1)
    z=np.array([[1]*4,[2]*4,[-1]*4])
    scores=aggregate(s,f,np.ones(f.shape),z,["D0","alt","B"],[0,1,1,1])
    alt=scores["models"]["alt"]
    assert alt["vs_first"]["PDMS"][0]==-.5 and alt["lost_F"][0]==.5
    assert "hit" not in scores["models"]["B"]["level"]
    assert np.isclose(alt["vs_B"]["PDMS"][0],-.5)
    json.dumps(scores,allow_nan=False)
    print("PASS: one-plan paired aggregation, unequal log sizes and F-only loss")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["generate","score","self-test"])
    p.add_argument("--work",type=Path)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--models",nargs="+")
    a=p.parse_args()
    if not __debug__ or (a.stage!="self-test" and not a.work):
        p.error("Use --work with an existing private folder and no -O")
    if a.stage=="self-test":
        test()
    elif a.stage=="generate" and a.models:
        generate(a.work/"fresh.npz",a.models)
    elif a.stage=="score":
        score(a.work/"fresh.npz",a.work/"one.json",a.workers)
    else:
        p.error("supply --models name:arm:trusted-checkpoint ...")
