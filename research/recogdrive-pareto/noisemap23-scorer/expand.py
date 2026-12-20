"""Nested expansion of the fixed D0-200 value training table. Only generate needs Torch."""
import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile

import numpy as np

P = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("expand_base", P/"noisemap20-selector/ranker.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
require = base.require
KEYS = [631107, 631117, 631127]
STAGE2 = 26222
SEED = 232610
PROOF = json.loads((base.DATA/"fitting.json").read_bytes())["full"]
ORIGIN = json.loads((P/"noisemap21-direct-results/inputs.json").read_bytes())["sha256"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def partition(g, split, ids):
    require(g.shape==split.shape and g.ndim==1 and np.isin(split,[0,1]).all(),"split")
    require(ids.ndim==1 and ids.dtype.kind in "iu" and len(np.unique(ids))==len(ids)
            and (ids>=0).all() and (ids<len(g)).all() and (split[ids]==0).all(),"old rows")
    require(not set(g[split==0]) & set(g[split==1]),"external log overlap")
    logs = np.unique(g[ids])
    held = np.random.default_rng(416020).permutation(logs)[:round(len(logs)*.2)]
    eligible = (split==0) & ~np.isin(g,held)
    eligible[ids] = False
    pool = np.random.default_rng(SEED).permutation(np.flatnonzero(eligible))
    return pool, np.isin(g[ids],held)


def layout(root,p1):
    for k in ("group.npy","split.npy"):
        require(sha(p1/"design"/k)==ORIGIN["design/design/"+k],"design SHA")
    g,split = base.design(p1)
    labels = root/"full/labels.npz"
    require(sha(labels)==PROOF["labels"],"original label SHA")
    with np.load(labels,allow_pickle=False) as f:
        require(f["sha"]==PROOF["generator"],"generator")
        ids = np.sort(f["row"])
    rows,held = partition(g,split,ids)
    for mask,key in ((~held,"training_hash"),(held,"validation_hash")):
        require(hashlib.sha256(ids[mask].tobytes()).hexdigest()==PROOF[key],"old split hash")
    require(len(ids)==8192 and held.sum()==1646 and len(rows)>=STAGE2,"size")
    return rows,g


def chunks(rows,limit):
    """Fixed breakpoints so smoke, medium and full collection share files."""
    n = len(rows)
    limit = n if limit==-1 else limit
    require(0<limit<=n,"limit")
    cuts = sorted(set(range(0,n,256)) | {i for i in (8,STAGE2,n) if i<=n})
    for idx,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
        if lo>=limit:
            break
        yield idx,lo,rows[lo:hi]


def store(path,**data):
    # Hard link within one directory refuses concurrent overwrite even on restart.
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez(f,**data)
            f.flush()
            os.link(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)


def read_chunk(folder,start,rows,scored=True):
    path = folder/f"raw-{start}.npz"
    with np.load(path,allow_pickle=False) as a:
        np.testing.assert_array_equal(a["row"],rows)
        np.testing.assert_array_equal(a["keys"],KEYS)
        require(a["sha"]==PROOF["generator"],"frozen model")
        x,p = a["x"],a["plans"]
    n = len(rows)
    require(x.shape==(n,1760) and p.shape==(n,25,8,3) and np.isfinite(x).all()
            and np.isfinite(p).all() and (x[:,-8:]>=0).all(),"raw layout")
    np.testing.assert_allclose(x[:,-8:].sum(1),1,atol=1e-5,rtol=0)
    if not scored:
        return x,p
    with np.load(folder/f"score-{start}.npz",allow_pickle=False) as a:
        np.testing.assert_array_equal(a["row"],rows)
        require(a["digest"]==sha(path) and a["independent"].item(),"raw hash or check")
        y = a["y"]
    require(y.shape==(n,25,9),"simulator layout")
    base.validate(y)
    return x,p,y


def extra(folder,root,p1,limit=STAGE2):
    """Read exactly limit NEW rows in deterministic order. -1 means all eligible rows."""
    rows,g = layout(Path(root),Path(p1))
    if limit==-1:
        limit = len(rows)
    groups = chunks(rows,limit)
    xs,ps,ys = [],[],[]
    for _,i,ids in groups:
        x,p,y = read_chunk(Path(folder),i,ids)
        xs.append(x)
        ps.append(p[:,:24])
        ys.append(y[:,:24])
    ids = rows[:limit]
    return (ids,np.concatenate(xs)[:limit],np.concatenate(ps)[:limit].reshape(-1,3,8,8,3),
            np.concatenate(ys)[:limit].reshape(-1,3,8,9),g[ids])


def generate(a,tasks):
    import torch
    import curve
    import extract
    extract.device()
    tokens = np.load(Path(os.environ["NAV8"])/"tokens.npy",allow_pickle=False)
    require(len(tokens)==103288 and hashlib.sha256(tokens.tobytes()).hexdigest()==
            (Path(os.environ["FEATURE_LOCAL"])/"complete").read_text().strip(),"VLM index")
    model,stamp = extract.checkpoint("full",200)
    require(stamp==PROOF["generator"] and extract.KEYS==KEYS,"D0/keys")
    captured = []
    def hook(_,args):
        captured.append(args[0].detach())
    route = model.action_head.route
    with torch.inference_mode(), route.register_forward_pre_hook(hook), route[-1].register_forward_pre_hook(hook):
        for i,ids in tasks:
            path = a.folder/f"raw-{i}.npz"
            if path.exists():
                read_chunk(a.folder,i,ids,False)
                continue
            features,plans = [],[]
            for j,row in enumerate(ids):
                t = str(tokens[row])
                obs = curve.read(row,t)
                captured.clear()
                p,pi = curve.run(model,obs,t,KEYS,0,j==0)
                require([tuple(v.shape) for v in captured]==[(1,1560),(1,192)],"route capture")
                features.append(np.r_[torch.cat(captured,1).cpu().float().numpy()[0],pi])
                plans.append(p)
            store(path,row=ids,x=np.stack(features),plans=np.stack(plans),keys=KEYS,sha=stamp)
            read_chunk(a.folder,i,ids,False)
            print("generated",i,len(ids),flush=True)


def independent(row,p,y,execute):
    """Detect pool-dependent progress normalization and index or class drift."""
    rev = execute((row,p[::-1].copy()))[::-1]
    np.testing.assert_allclose(y,rev,atol=1e-6,rtol=0)
    for j in (0,11,23):
        single = execute((row,p[j:j+1]))
        np.testing.assert_allclose(y[j:j+1],single,atol=1e-6,rtol=0)


def score_row(task):
    import label
    row,plans,check = task
    result = label.execute((row,plans))
    if check:
        independent(row,plans,result,label.execute)
    return result


def score(a,tasks):
    import label
    with mp.get_context("fork").Pool(a.workers,initializer=label.replay.init) as pool:
        for i,ids in tasks:
            path = a.folder/f"score-{i}.npz"
            if path.exists():
                read_chunk(a.folder,i,ids)
                continue
            _,p = read_chunk(a.folder,i,ids,False)
            items = ((r,plans,j==0) for j,(r,plans) in enumerate(zip(ids,p)))
            y = np.stack(list(pool.imap(score_row,items,chunksize=4)))
            base.validate(y)
            store(path,row=ids,digest=sha(a.folder/f"raw-{i}.npz"),y=y,independent=True)
            print("scored",i,len(ids),flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=("plan","generate","score","verify"))
    for name in ("folder","root","p1"):
        ap.add_argument(name,type=Path)
    ap.add_argument("--limit",type=int,default=STAGE2)
    ap.add_argument("--world",type=int,default=1)
    ap.add_argument("--rank",type=int,default=0)
    ap.add_argument("--workers",type=int,default=14)
    a = ap.parse_args()
    require(__debug__ and 0<=a.rank<a.world and a.workers>0,"shard/settings")
    rows,g = layout(a.root,a.p1)
    parts = list(chunks(rows,a.limit))
    n = len(rows) if a.limit==-1 else a.limit
    require(parts[-1][1]+len(parts[-1][2])==n,"collect 8, 256 multiples, 26222, or -1")
    require(a.world<=len(parts),"use fewer ranks for smoke")
    tasks = [(i,ids) for j,i,ids in parts if j%a.world==a.rank]
    info = dict(extra=n,eligible=len(rows),new_log_count=len(np.unique(g[rows[:n]])),
                total_train=6546+n,inner_validation=1646,usable_extra=n*24,generated=n*25,
                simulator_trajectories=n*25+28*len(parts),chunks=len(parts),
                generator=PROOF["generator"],keys=KEYS,order_sha=hashlib.sha256(rows[:n].tobytes()).hexdigest())
    if a.stage in ("generate","score"):
        require(a.p1.resolve()==Path(os.environ["P1"]).resolve(),"P1 environment")
        a.folder.mkdir(mode=0o700,parents=True,exist_ok=True)
        (generate if a.stage=="generate" else score)(a,tasks)
    if a.stage=="verify":
        ids,x,p,y,logs = extra(a.folder,a.root,a.p1,n)
        info.update(verified=True,mean_S=float(y[...,0].mean()),mean_F=float(y[...,7].mean()),
                    mean_match=float((y[...,8]==np.arange(8)).mean()),
                    digest=hashlib.sha256(b"".join(bytes.fromhex(sha(a.folder/f"score-{i}.npz"))
                                                   for _,i,_ in parts)).hexdigest())
    print(json.dumps(info,allow_nan=False))


if __name__=="__main__":
    main()
