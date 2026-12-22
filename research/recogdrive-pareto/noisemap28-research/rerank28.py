"""Frozen 8x2 pool, keys 91 and 137. Compare all predeclared masks, never select a hyperparameter."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import reliable28 as r
import routing
from heads import check
from eval23 import base, rebuild

p = r.p
M = (2,3,4)


def choose(q,v,m):
    check(q.ndim==2 and q.shape[1]==16 and v.shape==(len(q),8) and m in M,
          "two consecutive slots per request, top 2/3/4 requests")
    check(np.isfinite(q).all() and np.isfinite(v).all(),"nonfinite prediction")
    # Stable request order and first slot on ties, as in 24.
    order = np.argsort(-v,axis=1,kind="stable")
    mask = order.argsort(axis=1)[:,routing.Z] < m
    return np.where(mask,q,-np.inf).argmax(1)


def audit(q,rankers,y,ci):
    check(q.ndim==2 and len(q)%2==0 and y.shape==(len(q),16,9),"two keys per frame")
    i = np.arange(len(q))
    full_supply = y[...,0].max(1)>=.9
    def stats(idx):
        picked = y[i,idx]
        s = picked[:,0]
        return dict(p.cache.metrics(picked,routing.Z[idx]), severe=full_supply & (s<.60),
                    zero=s==0, S90=s>=.90)
    def summary(d):
        return ci({k:x.astype(float).reshape(-1,2) for k,x in d.items()})
    def compare(raw,ref):
        d = {k:raw[k].astype(float)-ref[k] for k in ref}
        d.update(gained=np.maximum(d["S"],0), given_back=np.maximum(-d["S"],0),
                 new_severe=raw["severe"] & ~ref["severe"],
                 fixed_severe=~raw["severe"] & ref["severe"])
        return summary(d)

    unmasked = stats(q.argmax(1))
    levels, paired, frames = {},{},{}
    for name,v in rankers.items():
        np.testing.assert_array_equal(v[::2],v[1::2])
        old = routing.summarize(q,v,y)
        for m in M:
            key = name+"_"+str(m)
            raw = stats(choose(q,v,m))
            for k in ("S","F","W","WS"):
                np.testing.assert_allclose(raw[k],old[f"v{m}_{k}"],rtol=0,atol=1e-6)
            a = {k[len(f"v{m}_"):]:val for k,val in old.items() if k.startswith(f"v{m}_")}
            levels[key] = summary({**raw,**a})
            paired[key+"_minus_full"] = compare(raw,unmasked)
            frames[key] = raw
    for m in M:
        ref = "Dense4096_"+str(m)
        for name in rankers:
            if name!="Dense4096":
                key = name+"_"+str(m)
                paired[key+"_minus_"+ref] = compare(frames[key],frames[ref])
    return dict(full=summary(dict(unmasked,oracle=y[...,0].max(1))),levels=levels,paired=paired)


@torch.no_grad()
def rank(model,ds,device,workers):
    values = []
    for _,t,e,g in DataLoader(ds,batch_size=16,shuffle=False,num_workers=workers):
        v = model.eval()(t.to(device),e.to(device),g.to(device))
        check(v.shape==(len(t),8),"request ranking")
        values.append(v.cpu().numpy())
    return np.concatenate(values).repeat(2,axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    a = parser.parse_args()
    os.umask(0o077)
    a.z,a.p1,old = (Path(os.environ[k]) for k in ("Z","P1","OLD"))
    dest = Path(os.environ["OUT"])/"reliable28"
    locked = p.fit26.read(dest/"inner.json")["weights"]
    ref = p.fit26.read(r.ROOT/"noisemap25-decision-results/components.json")
    old24 = p.fit26.read(r.ROOT/"noisemap24-intent-results/routing.json")
    rows,prior,_,ci = rebuild.previous(a)
    folder = old/"recovery/rebuilt"
    plans,values = rebuild.read_pool(folder,rows,prior)
    check(len(rows)==old24["frames"]==256 and old24["keys"]==[91,137],"held panel")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q,v,sig = routing.infer(old,rows,plans,8,device)
    digest = p.fit26.bank.digest
    check(sig==old24["weights"]==ref["weights"] and sig["one"]==locked["Dense4096"]
          and digest(q)==ref["locked_sha256"]["Q"] and digest(plans)==ref["locked_sha256"]["pool"],
          "reproduce Dense4096 before comparison")

    frames = p.records.Frames(os.environ["FEATURE_LOCAL"],os.environ["NAV8"])
    tokens = np.load(Path(os.environ["NAV8"])/"tokens.npy",allow_pickle=False)[rows].astype(str)
    ds = p.Observations(frames,rows,p.visual(rows,tokens,True))
    rankers = dict(Dense4096=v)
    for arm in ("value",*r.ARMS):
        if arm=="value":
            model,sha,_ = p.load_model(Path(os.environ["R27"])/"current/value",arm,"current",device)
        else:
            model,sha,_ = r.restore(dest/arm,arm,device)
        check(sha==locked[arm],"changed inner model")
        rankers[arm] = rank(model,ds,device,a.workers)

    # Held outcomes enter the audit only, never the ranking policy.
    with np.load(folder/"labels.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(f["row"],rows)
        y = f["y"]
        check(digest(y)==ref["labels_sha256"] and f["pool"].item()==digest(plans),"label identity")
    base.validate(y)
    rebuild.match(plans,values,prior,y)
    report = audit(q,rankers,y.reshape(-1,16,9),ci)
    for m in M:
        for k in ("S","delta","oracle","WS","prune_loss","rerank_loss","keep3","lost_W90"):
            np.testing.assert_allclose(report["levels"][f"Dense4096_{m}"][k],
                old24["metrics"][f"v{m}_{k}"],atol=2e-5,rtol=0)
    np.testing.assert_allclose(report["full"]["S"],old24["metrics"]["S"],atol=2e-5,rtol=0)
    report.update(scope="Cached fixed full 16-way Q. Top m request mask after scoring. "
                  "Severe uses original full 16 supply. Lost W90 denominator is all pools. "
                  "Gains/losses split per key before averaging. Frame then log balanced. "
                  "100 x [mean, paired log-bootstrap 95% lower, upper]. No resampling of plans or retuning.",
                  frames=len(rows),logs=13,keys=[91,137],weights=locked,Q_sha=sig["pool"])
    with (dest/"rerank.json").open("x") as f:
        json.dump(report,f,allow_nan=False,indent=1)
        f.write("\n")
    print({k:x["S"] for k,x in report["levels"].items()})


if __name__=="__main__":
    main()
