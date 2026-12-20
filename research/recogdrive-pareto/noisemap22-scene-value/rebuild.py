"""Diagnostic only: recover the exact former live K16 candidate sets, keeping all slots private."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
from scene import require, op, base
from delivery import baseline, load_run
import live
import audit
from assess import cache

Z = np.repeat(np.arange(8),2)


class Recorder:
    def __init__(self,heads):
        self.heads = heads

    def choose(self,obs,p,z):
        np.testing.assert_array_equal(z[0],Z)
        self.p = p[0].copy()
        self.values = np.stack([base.choose(h.get("pool"),obs,p,z)[2][0,:,0] for h in self.heads])
        require(self.values.shape==(3,16) and np.isfinite(self.values).all(),"head outputs")
        return self.values[0].argmax(keepdims=True)


def previous(a):
    proof,expected,_,rows,native,ci = baseline(a)
    runs = {}
    path = a.z/"main/models/top1"
    for arm in op.ARMS:
        name = arm+"-16"
        require(live.fingerprint(path,arm,16)==proof[name]["digest"],"old head fingerprint")
        _,runs[arm] = load_run(a.z/"main/live"/name,rows,native,proof=proof)
    return rows,runs,expected,ci


def match(p,v,ref,ys=None):
    """Arrays have [scene, key, (arm), slot, ...], prior runs only contain chosen slots."""
    i,j = np.indices(p.shape[:2])
    require(v.shape==(*p.shape[:2],3,16) and p.shape[1:]==(2,16,8,3),"capture dimensions")
    for t,arm in enumerate(op.ARMS):
        chosen = v[:,:,t].argmax(-1)
        old = ref[arm]
        np.testing.assert_array_equal(chosen,old["chosen"])
        np.testing.assert_array_equal(Z[chosen],old["z"])
        np.testing.assert_array_equal(p[i,j,chosen],old["plans"],err_msg="slot or generator drift")
        if ys is not None:
            np.testing.assert_array_equal(ys[i,j,chosen],old["y"],err_msg="replay drift")


def generate(a):
    import torch
    import curve
    import extract
    import table
    from export_bridge import cohort

    rows,ref,_,_ = previous(a)
    np.testing.assert_array_equal(cohort()[128:],rows)
    require(0<=a.rank<a.world<=len(rows),"shards")
    a.folder.mkdir(parents=True,exist_ok=True)
    target = a.folder/f"part-{a.rank}.npz"
    require(not target.exists(),"existing shard")
    tokens = np.load(Path(os.environ["NAV8"])/"tokens.npy",allow_pickle=False)
    require((Path(os.environ["FEATURE_LOCAL"])/"complete").read_text().strip()
            == hashlib.sha256(tokens.tobytes()).hexdigest(),"VLM cache")
    extract.device()
    model,sha = table.load("D0")
    require(sha==live.ARCHIVE,"D0")
    recorder = Recorder([op.Planner(a.z/"main/models/top1",arm) for arm in op.ARMS])
    plans,values = [],[]
    ix = np.arange(len(rows))[a.rank::a.world]
    with torch.inference_mode():
        for i in ix:
            t = str(tokens[rows[i]])
            x = curve.read(rows[i],t)
            for key in live.KEYS:
                eps = curve.rng(t,key,"control").standard_normal((16,6,1,8,3))
                live.plan_once(model,recorder,x,torch.as_tensor(eps,dtype=torch.float32,device="cuda"))
                plans.append(recorder.p)
                values.append(recorder.values)
    p = np.stack(plans).reshape(-1,2,16,8,3)
    v = np.stack(values).reshape(-1,2,3,16)
    match(p,v,{arm:{k:d[k][ix] for k in ("chosen","plans","z")} for arm,d in ref.items()})
    with target.open("xb") as f:
        np.savez(f,p=p,v=v,sha=sha,row=rows[ix],keys=live.KEYS,rank=a.rank,world=a.world)


def per_scene(task):
    import label
    row,p = task
    # Match the original evaluator's batch shape: one row, two control keys per simulator call.
    return np.stack([label.execute((row,p[:,slot].copy())) for slot in range(16)],axis=1)


def read_pool(folder,rows,ref):
    files = list(folder.glob("part-*.npz"))
    n = len(files)
    require(0<n<=len(rows),"missing shards")
    p,v = [],[]
    for i in range(n):
        with np.load(folder/f"part-{i}.npz",allow_pickle=False) as f:
            require(f["world"]==n and f["rank"]==i and f["sha"]==live.ARCHIVE,"shard mismatch")
            np.testing.assert_array_equal(f["row"],rows[i::n])
            np.testing.assert_array_equal(f["keys"],live.KEYS)
            p.append(f["p"])
            v.append(f["v"])
    order = np.concatenate([np.arange(len(rows))[i::n] for i in range(n)]).argsort()
    p,v = np.concatenate(p)[order],np.concatenate(v)[order]
    require(np.isfinite(p).all() and np.isfinite(v).all(),"nonfinite")
    match(p,v,ref)
    return p,v


def score(a):
    import label
    rows,ref,_,_ = previous(a)
    p,v = read_pool(a.folder,rows,ref)
    dest = a.folder/"labels.npz"
    require(not dest.exists(),"already scored")
    with mp.get_context("fork").Pool(a.workers,initializer=label.replay.init) as worker:
        y = np.stack(list(worker.imap(per_scene,zip(rows,p))))
    require(y.shape==(len(rows),2,16,9),"labels")
    base.validate(y)
    match(p,v,ref,y)
    with dest.open("xb") as f:
        np.savez(f,y=y,row=rows,pool=hashlib.sha256(p.tobytes()).hexdigest())


def report(a):
    rows,ref,old,ci = previous(a)
    p,v = read_pool(a.folder,rows,ref)
    with np.load(a.folder/"labels.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(f["row"],rows)
        require(f["pool"]==hashlib.sha256(p.tobytes()).hexdigest(),"label association")
        y = f["y"]
    base.validate(y)
    match(p,v,ref,y)
    labels = np.broadcast_to(Z,(len(rows)*2,16))
    pools = y.reshape(-1,16,9)
    pred = {name:v[:,:,j].reshape(-1,16) for j,name in enumerate(op.ARMS)}
    details = audit.pool(pred,pools,labels)
    by_scene = {k:{m:x.reshape(-1,2).mean(1) for m,x in d.items()} for k,d in details.items()}
    levels = {k:ci(d) for k,d in by_scene.items()}
    for name in op.ARMS:
        for t,expected in old[name+"-16"].items():
            np.testing.assert_allclose(levels[name][t],expected,atol=2e-5,rtol=0)
    g = base.design(a.p1)[0][rows]
    oracle = ci(dict(best_S=y[...,0].max(-1),best_R=(y[...,0]*y[...,7]).max(-1)))
    doc = dict(scope="Diagnostic only, original D0-200 live 91/137. 8192 regenerated and replayed.",
               oracle=oracle,levels=levels,capture_pct=audit.ratios(by_scene,g))
    with (a.folder.parent/"reconstructed.json").open("x") as f:
        json.dump(doc,f,indent=1,allow_nan=False)
        f.write("\n")
    print(oracle)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["generate","score","report"])
    for name in ("z","p1","folder"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--rank",type=int,default=0)
    parser.add_argument("--world",type=int,default=1)
    parser.add_argument("--workers",type=int,default=14)
    a = parser.parse_args()
    {"generate":generate,"score":score,"report":report}[a.stage](a)
