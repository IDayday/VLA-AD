"""Frozen-pool evaluation and a separate K16 live generation and replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from heads import check
import eval23 as prev
from eval23 import rebuild, live, base, delivery, cache, audit, save
from records import Frames
from fit24 import ROOT, PARENTS, frozen
from scorer24 import Judge, prior, select_scores


def fingerprint(run):
    return hashlib.sha256((run/"best.pt").read_bytes()).hexdigest()


class Selector:
    def __init__(self,run,device):
        self.device = device
        f = json.loads((run/"fit.json").read_bytes())
        state = torch.load(run/"best.pt",map_location="cpu",weights_only=True)
        self.meta = meta = state["meta"]
        self.parent = meta["parent"]
        check(f["complete"] and f["meta"]==meta and state["step"]==f["best"]["step"]
              and PARENTS[meta["tier"]]==self.parent,"incomplete checkpoint")
        self.teacher,digest = frozen(self.parent,device)
        check(meta["teacher"]==digest,"parent")
        self.judge = Judge(meta["arm"],width=meta["width"]).to(device)
        self.judge.load_state_dict(state["model"])
        self.judge.eval()
        self.signature = fingerprint(run)

    def bind(self,tokens,state):
        self.batch = tokens.to(self.device),state.to(self.device)

    @torch.no_grad()
    def options(self,p):
        t,e = self.batch
        p = torch.as_tensor(p,dtype=torch.float32,device=self.device)
        out = self.judge(t,e,p,*prior(self.teacher,t,e,p))
        check(torch.isfinite(out["score"]).all(),"nonfinite logits")
        best = select_scores(out,"leaders")
        # -1 mask is for selection only, never for calibration.
        return out["base"].cpu().numpy(),out["score"].cpu().numpy(),best.cpu().numpy()

    def choose(self,obs,p,z):
        np.testing.assert_array_equal(z,np.tile(rebuild.Z,(len(p),1)))
        return self.options(p)[1].argmax(1)


def metrics(pred,y,reference):
    z = np.tile(rebuild.Z,(len(y),1))
    values = audit.pool(pred,y,z)
    opp = prev.opportunity(pred,y,z)
    idx = np.arange(len(y))
    s = y[...,0]
    old = s[idx,pred[reference].argmax(1)]
    for k,v in values.items():
        v.update(opp[k])
        delta = v["S"]-old
        v["gained"] = delta.clip(min=0)
        v["given_back"] = (-delta).clip(min=0)
        v["lost90"] = ((old>=.9)&(v["S"]<.9)).astype(float)
        v["new90"] = ((old<.9)&(v["S"]>=.9)).astype(float)
        v["within1"] = (v["regret"]<=.0100001).astype(float)
        v["within3"] = (v["regret"]<=.0300001).astype(float)
        if k.endswith(".leaders"):
            # Only 8 live options in this diagnostic, no probability interpretation.
            v.pop("mae")
    return values


def pool(a):
    rows,ref,_,ci = rebuild.previous(a)
    path = Path(os.environ["OLD"])/"recovery/rebuilt"
    plans,oldv = rebuild.read_pool(path,rows,ref)
    proof = json.loads((ROOT/"runs.json").read_bytes())
    check(hashlib.sha256(plans.tobytes()).hexdigest()==proof["pool_sha256"],"pool")
    frames = Frames(os.environ["FEATURE_LOCAL"],os.environ["NAV8"])
    pred,digests = {},{}
    parent = None
    for run in [a.run,*a.other]:
        model = Selector(run,a.device)
        if parent is None:
            parent = model.parent
        check(model.parent==parent and run.name not in pred and run.name!=parent,"compare like with like")
        digests[run.name] = model.signature
        outputs = []
        for start in range(0,len(rows),a.batch):
            t,s = [torch.stack(x) for x in zip(*(frames(r) for r in rows[start:start+a.batch]))]
            model.bind(t.repeat_interleave(2,0),s.repeat_interleave(2,0))
            outputs.append(model.options(plans[start:start+a.batch].reshape(-1,16,8,3)))
        q,u,h = [np.concatenate(v) for v in zip(*outputs)]
        if parent in pred:
            np.testing.assert_array_equal(q.argmax(1),pred[parent].argmax(1))
        pred[parent],pred[run.name],pred[run.name+".leaders"] = q,u,h
    # Only now inspect simulated outcomes.
    with np.load(path/"labels.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(f["row"],rows)
        check(f["pool"].item()==proof["pool_sha256"],"unexpected pool")
        y = f["y"]
    check(hashlib.sha256(y.tobytes()).hexdigest()==proof["labels_sha256"],"labels")
    base.validate(y)
    rebuild.match(plans,oldv,ref,y)
    y = y.reshape(-1,16,9)
    out = metrics(pred,y,parent)
    avg = {k:{n:t.reshape(len(rows),2).mean(1) for n,t in v.items()} for k,v in out.items()}
    levels = {k:ci(v) for k,v in avg.items()}
    expected = json.loads((ROOT/parent/"actual-16.json").read_bytes())["levels"][parent]
    for k in ("S","W90","F","WS"):
        np.testing.assert_allclose(levels[parent][k],expected[k],atol=2e-5,rtol=0)
    name = a.run.name
    pairs = [(name,k) for k in pred if k!=name] + [
        (k+".leaders",parent) for k in digests]
    changes,deltas = {},{}
    for u,b in pairs:
        tag = u+"_minus_"+b
        deltas[tag] = cache.deltas(ci,avg[u],avg[b])
        switch = audit.change(pred[u],pred[b],y[...,0],np.tile(rebuild.Z,(len(y),1)))
        changes[tag] = ci({k:x.reshape(len(rows),2) for k,x in switch.items()})
        if u.endswith(".leaders") and b==parent:
            np.testing.assert_allclose(switch["within_change"],0.,atol=1e-6)
    save(a.run/"pool.json",dict(parent=parent,primary=name,locked=digests,levels=levels,
                               differences=deltas,switch=changes,capture=audit.ratios(avg,base.design(a.p1)[0][rows])))
    print(name,levels[name]["S"])


def generate(a):
    import curve
    import extract
    import table
    from export_bridge import cohort
    check(0<=a.rank<a.world<=256 and a.device.type=="cuda","sharding or GPU")
    dest = a.out/f"part-{a.rank}.npz"
    check(not dest.exists() and not (a.out/"scores.npz").exists(),"existing")
    a.out.mkdir(parents=True,exist_ok=True)
    dec = Selector(a.run,a.device)
    rows = cohort()[128:][a.rank::a.world]
    tokens = np.load(Path(os.environ["NAV8"])/"tokens.npy",allow_pickle=False)
    check((Path(os.environ["FEATURE_LOCAL"])/"complete").read_text().strip()==
          hashlib.sha256(tokens.tobytes()).hexdigest(),"cache")
    extract.device()
    agent,sha = table.load("D0")
    check(sha==live.ARCHIVE,"D0")
    rec = []
    with torch.inference_mode():
        for i in rows:
            token = str(tokens[i])
            obs = curve.read(i,token)
            state = torch.cat([obs["history_trajectory"].flatten(1),obs["status_feature"],
                               obs["high_command_one_hot"]],1)
            for key in live.KEYS:
                init = curve.rng(token,key,"control").standard_normal((a.k,6,1,8,3))
                eps = torch.as_tensor(init,dtype=torch.float32,device="cuda")
                torch.cuda.synchronize()
                start = time.monotonic()
                dec.bind(obs["last_hidden_state"],state)
                p,z,n,j = live.plan_once(agent,dec,obs,eps)
                torch.cuda.synchronize()
                rec.append((p,z,n,j,time.monotonic()-start))
    p,z,n,j,t = map(np.asarray,zip(*rec))
    with dest.open("xb") as f:
        np.savez(f,rank=a.rank,world=a.world,keys=live.KEYS,row=rows,plans=p.reshape(-1,2,8,3),
                 z=z.reshape(-1,2),chosen=j.reshape(-1,2),native=n.reshape(-1,2),arm=a.run.name,
                 sha=sha,k=a.k,digest=dec.signature,elapsed=t.reshape(-1,2))


def diagnostics(y,z):
    d = delivery.stats(y,z)
    d.update(comfort=y[...,5],direction=y[...,6],below60=(y[...,0]<.60).astype(float),
             request_match=(y[...,8]==z).astype(float))
    return d


def checked_run(run,k,rows,native):
    folder = run/("live"+str(k))
    meta,raw = live.join(folder,rows)
    digest = fingerprint(run)
    check(meta["arm"]==run.name and meta["digest"]==digest and meta["k"]==k,"arm")
    with np.load(folder/"scores.npz",allow_pickle=False) as f:
        for field,val in dict(**meta,keys=live.KEYS,row=rows,native=native).items():
            np.testing.assert_array_equal(f[field],val)
        for field in ("elapsed","chosen","z"):
            np.testing.assert_array_equal(f[field],raw[field])
        y = f["y"]
    base.validate(y)
    check(y.shape==(len(rows),2,9),"scores")
    return dict(**raw,**meta,y=y)


def compare(a):
    proof,expected,values,rows,native,ci = delivery.baseline(a)
    old = Path(os.environ["OLD"])
    parent = Selector(a.run,torch.device("cpu")).parent
    receipt = json.loads((ROOT/"runs.json").read_bytes())["fits"]
    previous = {}
    for kind in (1,16):
        name = parent if kind==16 else parent+".one"
        path = old/parent/("live"+str(kind))
        check(hashlib.sha256((path/"scores.npz").read_bytes()).hexdigest()==
              receipt[parent]["live"][str(kind)]["scores_sha256"],"prior labels")
        raw = prev.checked_run(old/parent,kind,rows,native)
        values[name] = diagnostics(raw["y"],raw["z"])
        if kind==16:
            previous[name] = raw
    primary = a.run.name
    paired = {}
    for run in [a.run,*a.other]:
        check(run.name not in values and Selector(run,torch.device("cpu")).parent==parent,"arm")
        raw = checked_run(run,16,rows,native)
        previous[run.name] = raw
        values[run.name] = diagnostics(raw["y"],raw["z"])
    for name,d in previous.items():
        if name!=primary:
            paired[name] = delivery.same_slots(previous[primary],d)
    diff = {k:cache.deltas(ci,values[primary],d) for k,d in values.items() if k!=primary}
    guards = {k:all(d[t][1]>=lo for t,lo in (("F",-1),("W",-1),("WS",-.5)))
              for k,d in diff.items() if "WS" in d}
    levels = {k:ci(d) for k,d in values.items()}
    same_pool = None
    if (a.run/"pool.json").exists():
        diagnostic = json.loads((a.run/"pool.json").read_bytes())
        check(diagnostic["locked"][primary]==fingerprint(a.run),"diagnostic weight")
        same_pool = {k:levels[primary][k][0]-diagnostic["levels"][primary][k][0]
                     for k in ("S","W90","W","F")}
    save(a.run/"actual-16.json",dict(arm=primary,levels=levels,differences=diff,guards=guards,
             shared=paired,live_minus_batched=same_pool,generated=8192,replayed=512,
             seconds_p50_p95=np.quantile(previous[primary]["elapsed"],[.5,.95]).tolist()))
    print(primary,levels[primary]["S"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=["pool","generate","score","compare"])
    p.add_argument("run",type=Path)
    p.add_argument("--other",action="append",type=Path,default=[])
    for k,v in dict(world=1,rank=0,workers=14,batch=8).items():
        p.add_argument("--"+k,type=int,default=v)
    a = p.parse_args()
    a.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.k,a.out = 16,a.run/"live16"
    if a.stage in ("pool","compare"):
        a.z,a.p1 = Path(os.environ["Z"]),Path(os.environ["P1"])
    {"pool":pool,"generate":generate,"score":live.score,"compare":compare}[a.stage](a)
