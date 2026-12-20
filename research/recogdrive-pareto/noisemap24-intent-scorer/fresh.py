"""Train-only, independent-noise 8x2 D0 draws for fitting a second-stage scorer."""
import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

import bank
import expand

require = expand.require
P = Path(__file__).resolve().parent.parent
KEY = 24061907
REQUESTS = np.arange(8).repeat(2)
SINGLE = (0, 7, 15)
spec = importlib.util.spec_from_file_location("frozen_live", P/"noisemap21-direct-value/live.py")
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)


def eligible(root, p1):
    """Reproduce the Dense4096 fit IDs, then take only the unused suffix."""
    rows, g = expand.layout(Path(root),Path(p1))
    fit, allowed, held = bank.training_rows(p1)
    receipts = P/"noisemap23-scorer-results"
    proof = json.loads((receipts/"plan.json").read_bytes())
    dense = json.loads((receipts/"Dense4096/run.json").read_bytes())
    n = expand.STAGE2
    require(len(rows)==proof["eligible"] and n==proof["extra"]==dense["extra"]
            and live.FROZEN==dense["sha"]==proof["generator"],"Dense identity")
    require(bank.digest(rows[:n])==proof["order_sha"] and
            bank.digest(np.concatenate([fit,rows[:n]]))==dense["rows"],"Dense rows")
    np.testing.assert_array_equal(np.sort(np.r_[fit,rows]),allowed)
    require(not set(g[held]) & set(g[rows]),"held logs")
    return rows[n:],g


def chunks(rows,limit):
    # Smoke is the first block. Ranks may change between stages.
    n = len(rows) if limit==-1 else limit
    require(0<n<=len(rows) and (n==8 or n%256==0 or n==len(rows)),"limit")
    cuts = sorted(set(range(0,n,256)) | {min(n,8),n})
    return [(i,rows[i:j]) for i,j in zip(cuts,cuts[1:])]


class Capture:
    def choose(self,obs,p,z):
        np.testing.assert_array_equal(z,REQUESTS[None])
        self.plans = p[0].copy()
        return np.zeros(1,dtype=int)


def read(folder,start,rows,scored=True):
    raw = folder/f"raw-{start}.npz"
    with np.load(raw,allow_pickle=False) as d:
        np.testing.assert_array_equal(d["row"],rows)
        np.testing.assert_array_equal(d["requests"],REQUESTS)
        require(d["key"]==KEY and d["archive"]==live.ARCHIVE,"model or RNG")
        plans = d["plans"]
        require(plans.shape==(len(rows),16,8,3) and np.isfinite(plans).all()
                and bank.digest(plans)==d["plans_sha"],"proposal digest/layout")
    if not scored:
        return plans
    with np.load(folder/f"score-{start}.npz",allow_pickle=False) as d:
        np.testing.assert_array_equal(d["row"],rows)
        require(d["raw_sha"]==expand.sha(raw) and d["checked"].item(),"raw digest/check")
        y = d["y"]
        require(y.shape==(len(rows),16,9) and d["outcome_sha"]==bank.digest(y),"label digest/layout")
    expand.base.validate(y)
    require(y[...,:7].min()>=0 and y[...,:7].max()<=1.00001,"V1 range")
    return plans,y


def load(folder,root,p1,limit):
    """No validation examples. The third return value is targets, never model input."""
    rows,g = eligible(root,p1)
    parts = chunks(rows,limit)
    ps,ys = zip(*(read(Path(folder),i,ids) for i,ids in parts))
    ids = np.concatenate([r for _,r in parts])
    return ids,np.concatenate(ps),np.concatenate(ys),g[ids]


def generate(a,tasks):
    import torch
    import curve
    import extract
    import table
    extract.device()
    tokens = np.load(Path(os.environ["NAV8"])/"tokens.npy",allow_pickle=False)
    index = bank.digest(tokens)
    require(index==json.loads(bank.RECEIPT.read_bytes())["sources"]["tokens"] and
            index==(Path(os.environ["FEATURE_LOCAL"])/"complete").read_text().strip(),"VLM index")
    model,stamp = table.load("D0")
    require(stamp==live.ARCHIVE and KEY not in (*table.KEYS,*expand.KEYS,*live.KEYS),"D0/key")
    with torch.inference_mode():
        for start,rows in tasks:
            raw = a.folder/f"raw-{start}.npz"
            if raw.exists():
                read(a.folder,start,rows,False)
                continue
            candidates = []
            for row in rows:
                t = str(tokens[row])
                x = curve.read(row,t)
                noise = curve.rng(t,KEY,"control").standard_normal((16,6,1,8,3))
                rec = Capture()
                live.plan_once(model,rec,x,torch.as_tensor(noise,dtype=torch.float32,device="cuda"))
                candidates.append(rec.plans)
            plans = np.stack(candidates)
            require(np.isfinite(plans).all(),"nonfinite D0")
            expand.store(raw,row=rows,key=KEY,requests=REQUESTS,archive=stamp,
                         plans=plans,plans_sha=bank.digest(plans))
            read(a.folder,start,rows,False)
            print("generated",start,len(rows),flush=True)


def replay(row,p,check,execute):
    y = execute((row,p))
    if check:
        reverse = execute((row,p[::-1].copy()))[::-1]
        np.testing.assert_allclose(y,reverse,atol=1e-6,rtol=0)
        for j in SINGLE:
            np.testing.assert_allclose(y[j:j+1],execute((row,p[j:j+1])),atol=1e-6,rtol=0)
    return y


def score_row(task):
    import label
    return replay(*task,label.execute)


def score(a,tasks):
    import label
    with mp.get_context("fork").Pool(a.workers,initializer=label.replay.init) as pool:
        for i,ids in tasks:
            path = a.folder/f"score-{i}.npz"
            if path.exists():
                read(a.folder,i,ids)
                continue
            p = read(a.folder,i,ids,False)
            jobs = ((r,t,j==0) for j,(r,t) in enumerate(zip(ids,p)))
            y = np.stack(list(pool.imap(score_row,jobs,chunksize=4)))
            expand.base.validate(y)
            expand.store(path,row=ids,y=y,raw_sha=expand.sha(a.folder/f"raw-{i}.npz"),
                         outcome_sha=bank.digest(y),checked=True)
            read(a.folder,i,ids)
            print("scored",i,len(ids),flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=("plan","generate","score","verify"))
    for name in ("folder","root","p1"):
        ap.add_argument(name,type=Path)
    ap.add_argument("--limit",type=int,default=16384)
    ap.add_argument("--world",type=int,default=1)
    ap.add_argument("--rank",type=int,default=0)
    ap.add_argument("--workers",type=int,default=14)
    a = ap.parse_args()
    rows,g = eligible(a.root,a.p1)
    parts = chunks(rows,a.limit)
    require(__debug__ and 0<=a.rank<a.world<=len(parts) and a.workers>0,"rank or workers")
    n = len(rows) if a.limit==-1 else a.limit
    info = dict(train=n,eligible=len(rows),logs=len(np.unique(g[rows[:n]])),generated=n*16,
                simulator_trajectories=n*16+(16+len(SINGLE))*len(parts),chunks=len(parts),
                archive=live.ARCHIVE,key=KEY,order_sha=bank.digest(rows[:n]))
    if a.stage in ("generate","score"):
        for name,path in (("NEW",a.root),("P1",a.p1)):
            require(path.resolve()==Path(os.environ[name]).resolve(),"wrong "+name)
        a.folder.mkdir(mode=0o700,parents=True,exist_ok=True)
        (generate if a.stage=="generate" else score)(a,parts[a.rank::a.world])
    if a.stage=="verify":
        _,_,y,_ = load(a.folder,a.root,a.p1,n)
        info.update(verified=True,mean_S=float(y[...,0].mean()),mean_F=float(y[...,7].mean()),
                    mean_match=float((y[...,8]==REQUESTS).mean()),
                    digest=hashlib.sha256(b"".join(bytes.fromhex(expand.sha(a.folder/f"score-{i}.npz"))
                                                   for i,_ in parts)).hexdigest())
    print(json.dumps(info,allow_nan=False))


if __name__=="__main__":
    main()
