"""Epoch-level D0 evaluation. Launch decode, score, then report as separate commands.
Reuse the 27 live-env.sh PYTHONPATH. Keep all shards and scores in private storage.
Only report JSON goes to the repository. All evaluation feedback is additional.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KEYS = list(range(270101,270107))
ARCHIVE = json.loads((ROOT/"noisemap27-intent-results/data/identity.json").read_bytes())["archive"]


def check(ok,label):
    if not ok:
        raise ValueError(label)


def design(name):
    return np.load(Path(os.environ["P1"])/"design"/(name+".npy"),allow_pickle=False)


def panel(name):
    if name=="dev":
        from export_bridge import cohort
        ids = cohort()[128:]
    else:
        with np.load(Path(os.environ["P1"])/"attribution/e50/frozen/panel-1.npz",allow_pickle=False) as d:
            ids = d["ids"]
    n,k = {"dev":(256,13),"extra":(992,31)}[name]
    split,logs = design("split"),design("group")
    check(ids.shape==(n,) and ids.dtype.kind in "iu" and (ids>=0).all()
          and len(np.unique(ids))==n and (split[ids]==1).all() and len(np.unique(logs[ids]))==k
          and not np.intersect1d(logs[ids],logs[split==0]).size,"held evaluation panel")
    return ids


def decode(a):
    import torch
    import curve, extract, intent_model, solo
    from export_bridge import file_sha
    extract.device()
    torch.set_num_threads(1)
    tokens = np.load(Path(os.environ["NAV8"])/"tokens.npy",allow_pickle=False)
    check((Path(os.environ["FEATURE_LOCAL"])/"complete").read_text().strip()
          ==hashlib.sha256(tokens.tobytes()).hexdigest(),"feature index")
    ids = panel(a.panel)
    check(0<=a.rank<a.world<=len(ids),"sharding")
    ids = ids[a.rank::a.world]
    ck = torch.load(a.ckpt,map_location="cpu",weights_only=True)
    check(ck["sha"]==ARCHIVE and all(k.startswith("agent.") for k in ck["state_dict"]),"D0 archive")
    meta = dict(arm=ck["arm"],step=int(ck["step"]),epoch=int(ck["epoch"]),sha=ck["sha"],
                checkpoint=file_sha(a.ckpt),world=a.world,panel=a.panel,forced=a.forced,keys=KEYS)
    agent = intent_model.create("D0","stage2")
    agent.load_state_dict({k.removeprefix("agent."):v for k,v in ck["state_dict"].items()},strict=True)
    agent.cuda().eval()
    del ck
    decoded,probs,errors = [],[],[]
    with torch.inference_mode():
        for j,i in enumerate(ids):
            token = str(tokens[i])
            x = curve.read(i,token)
            prob = curve.route(agent,x).softmax(1)[0].cpu().numpy()
            z = int(prob.argmax())
            pp = []
            for key in KEYS:
                eps = torch.as_tensor(curve.rng(token,key,"control").standard_normal((6,1,8,3)),
                                      dtype=torch.float32,device="cuda")
                pp.append(solo.solve(agent,x,eps,z))
            one = np.stack(pp)
            p = one[:,None]
            if a.forced:
                all_plans,pi = curve.run(agent,x,token,KEYS,0,False)
                np.testing.assert_allclose(prob,pi,rtol=1e-5,atol=1e-6)
                batch = all_plans[:-1].reshape(len(KEYS),8,8,3)
                errors.append(float(np.abs(batch[:,z]-one).max()))
                if not j:
                    np.testing.assert_allclose(batch[:,z],one,atol=3e-4,rtol=1e-4)
                p = np.concatenate((p,batch),axis=1)
            check(np.isfinite(p).all() and np.isfinite(prob).all(),"invalid decode")
            decoded.append(p)
            probs.append(prob)
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/f"rank-{a.rank}.npz").open("xb") as f:
        np.savez(f,row=ids,pi=probs,p=decoded,meta=json.dumps(meta,sort_keys=True),
                 batch_error=max(errors,default=0.))


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def score(a):
    import label
    first = read(a.out/"rank-0.npz")
    meta = json.loads(first["meta"].item())
    ids = panel(meta["panel"])
    world = meta["world"]
    check(meta["sha"]==ARCHIVE and meta["keys"]==KEYS and 1<=world<=len(ids),"identity")
    count = 9 if meta["forced"] else 1
    plans = np.empty((len(ids),len(KEYS),count,8,3),dtype=np.float32)
    pi = np.empty((len(ids),8),dtype=np.float32)
    err = 0.
    for rank in range(world):
        data = read(a.out/f"rank-{rank}.npz")
        np.testing.assert_array_equal(data["row"],ids[rank::world])
        check(data["meta"].item()==first["meta"].item()
              and data["p"].shape==plans[rank::world].shape
              and data["pi"].shape==pi[rank::world].shape,"shard")
        pi[rank::world],plans[rank::world] = data["pi"],data["p"]
        err = max(err,float(data["batch_error"]))
    check(np.isfinite(plans).all() and a.workers>0,"invalid replay")
    flat = plans.reshape(len(ids),-1,8,3)
    samples = [0,len(flat[0])//2,len(flat[0])-1]
    with mp.get_context("fork").Pool(a.workers,initializer=label.replay.init) as pool:
        results = list(pool.imap(label.execute,zip(ids,flat)))
        scalar = pool.map(label.execute,[(ids[0],flat[0,k:k+1]) for k in samples])
    np.testing.assert_allclose(np.stack(scalar)[:,0],results[0][samples],rtol=0,atol=1e-6)
    y = np.stack(results).reshape(len(ids),len(KEYS),count,9)
    with (a.out/"scores.npz").open("xb") as f:
        np.savez(f,y=y,row=ids,pi=pi,meta=first["meta"],batch_error=err)


def measure(data):
    from ranker import validate
    from replay import metrics
    meta = json.loads(data["meta"].item())
    y,pi = data["y"],data["pi"].astype(float)
    check(meta["sha"]==ARCHIVE and meta["keys"]==KEYS and pi.shape==(len(y),8)
          and (pi>=0).all() and y.shape==(len(data["row"]),len(KEYS),9 if meta["forced"] else 1,9),
          "result layout")
    validate(y)
    np.testing.assert_allclose(pi.sum(1),1,atol=1e-6,rtol=0)
    pi = pi/pi.sum(1,keepdims=True)
    z = pi.argmax(1)
    one = y[:,:,0]
    s = one[...,0]
    fields = metrics(one,z[:,None]) | dict(low60=s<.60,zero=s==0,S90=s>=.90,
                                          comfort=one[...,5],DDC=one[...,6])
    raw = {k:v.mean(1,dtype=float) for k,v in fields.items()}
    raw.update({f"share_{k}":(z==k).astype(float) for k in range(8)})
    raw["max_pi"] = pi.max(1)
    q = None
    if meta["forced"]:
        grid = y[:,:,1:]
        u = metrics(grid,np.arange(8))
        q = u["S"].mean(1,dtype=float)
        greedy = q[np.arange(len(q)),z]
        raw.update(J=(q*pi).sum(1),G_grid=greedy,batch_minus_single=greedy-raw["S"],
                   severe=((s<.60)&(grid[...,0].max(-1)>=.90)).mean(1),
                   forced_W=u["W"].mean((1,2)),forced_W90=u["W90"].mean((1,2)),
                   oracle_request=q.max(1),oracle_same_key=u["S"].max(-1).mean(1),
                   repeat_W=u["W"].astype(bool).all(1).mean(1))
    return meta,raw,pi,q


def compare(current,reference):
    meta,a,p,q = current
    before,b,p0,q0 = reference
    check(meta["panel"]==before["panel"],"mixed panels")
    d = {k:v-b[k] for k,v in a.items() if k in b}
    z,z0 = p.argmax(1),p0.argmax(1)
    d.update(changed=(z!=z0).astype(float),gained=d["S"].clip(min=0),
             given_back=(-d["S"]).clip(min=0))
    if q is not None and q0 is not None:
        for name,now,old in [("J",p,p0),("G_grid",np.eye(8)[z],np.eye(8)[z0])]:
            r = ((now-old)*(q+q0)*.5).sum(1)
            e = ((now+old)*(q-q0)*.5).sum(1)
            np.testing.assert_allclose(r+e,d[name],rtol=0,atol=1e-8)
            d[name+"_route"] = r
            d[name+"_execution"] = e
    return d


def retention(current,previous):
    """Fixed denominators. Keep seedwise wins separate from any win on a request."""
    hits,stable = [],[]
    for run in (previous,current):
        grid = run["y"][:,:,1:]
        matched = (grid[...,7]>.5) & (grid[...,8]==np.arange(8))
        good = matched & (grid[...,0]>=.90)
        hits.append(good)
        stable.append(matched.all(1))
    d = {}
    for label,(before,now) in (("slot90",hits),("any90",[a.any(1) for a in hits]),
                               ("repeat90",[a.sum(1)>=4 for a in hits]),("stableW",stable)):
        d[label+"_original"] = before.reshape(len(before),-1).mean(1)
        for k,hit in (("lost",before & ~now),("added",now & ~before),("kept",before & now)):
            d[label+"_"+k] = hit.reshape(len(hit),-1).mean(1)
    return d


def report(a):
    # Separate process from label.execute, which also uses a module named replay.
    sys.path.insert(0,str(ROOT/"noisemap20-selector"))
    from replay import ci_fn
    base = read(a.out/"scores.npz")
    cur = measure(base)
    m,raw,_,_ = cur
    ids = panel(m["panel"])
    np.testing.assert_array_equal(ids,base["row"])
    logs = design("group")[ids]
    ci = ci_fn(logs)
    result = dict(meta=m,frames=len(ids),logs=len(np.unique(logs)),
                  evaluation_scores=len(ids)*len(KEYS)*(9 if m["forced"] else 1),
                  scalar_checks=3,max_batch_error=float(base["batch_error"]),
                  notes="100 x equal-log means, paired log bootstrap 95% intervals. S uses "
                        "single decodes. J uses the route distribution with the deployment "
                        "sampler. G_grid uses the top request in the forced grid. Decomposition "
                        "averages both substitution orders on measured grid scores. Oracle "
                        "values use held outcomes and cannot select the deployment trajectory.",
                  levels=ci(raw),paired=[])
    for folder in a.reference:
        b = read(folder/"scores.npz")
        np.testing.assert_array_equal(ids,b["row"])
        ref = measure(b)
        pair = dict(reference=ref[0],delta=ci(compare(cur,ref)))
        if m["forced"] and ref[0]["forced"]:
            pair["retention"] = ci(retention(base,b))
        result["paired"].append(pair)
    with (a.out/"report.json").open("x") as f:
        json.dump(result,f,indent=1,allow_nan=False)
        f.write("\n")
    print(m["arm"],m["step"],result["levels"]["S"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command",choices=["decode","score","report"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ckpt",type=Path)
    p.add_argument("--panel",choices=["dev","extra"],default="dev")
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--world",type=int,default=1)
    p.add_argument("--workers",type=int,default=32)
    p.add_argument("--forced",action="store_true")
    p.add_argument("--reference",action="append",type=Path,default=[])
    a = p.parse_args()
    check(a.out.is_absolute() and (a.command!="decode" or a.ckpt is not None),"absolute private out or missing ckpt")
    dict(decode=decode,score=score,report=report)[a.command](a)
