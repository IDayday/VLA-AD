"""Hold-out only. Same-pool counterfactuals and true one-decode decisions use distinct paths."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from heads import check, Scorer, outputs, weights_for_readout
from records import Frames, base
from learn23 import modes
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"noisemap22-scene-value"))
import delivery
import rebuild
import audit
import live
from assess import cache


class Decision:
    def __init__(self,run,k,device):
        self.kind = "one" if k==1 else "pool"
        path = Path(run)/(self.kind+".pt")
        meta = json.loads((Path(run)/"fit.json").read_text())
        d = torch.load(path,map_location="cpu",weights_only=True)
        check(d["stamp"]==meta["config"] and meta["complete"] and
              d["stamp"]["sha"]==live.FROZEN and d["kind"]==self.kind and
              d["step"]==meta["best"][self.kind]["step"],"unlocked model")
        self.device,self.recipe = device,d["stamp"]["recipe"]
        self.rule = modes(self.recipe)[0]
        check(self.rule==d["readout"],"wrong primary readout")
        self.signature = hashlib.sha256(path.read_bytes()).hexdigest()
        self.net = Scorer(**d["config"]).to(device)
        self.net.load_state_dict(d["weights"],strict=True)
        self.net.eval()

    @torch.no_grad()
    def bind(self,tokens,state):
        self.ctx = self.net.encode(tokens.to(self.device),state.to(self.device))
        self.v = self.net.route(self.ctx).sigmoid()
        check(torch.isfinite(self.v).all(),"routing")
        return self

    def intent(self,obs):
        check(self.kind=="one","route before decoding")
        return self.v.argmax(1).cpu().numpy()

    @torch.no_grad()
    def options(self,p,z):
        check(self.kind=="pool" and p.shape[:2]==z.shape,"budget")
        q = self.net.score(self.ctx,torch.as_tensor(p,device=self.device,dtype=torch.float32))
        req = torch.as_tensor(z,dtype=torch.long,device=self.device)
        preds = outputs(q)
        result = {}
        for name in modes(self.recipe):
            raw = preds[name]
            for alpha in (0.,.5,1.):
                result[name+"_"+str(alpha)] = weights_for_readout(raw,self.v,req,alpha).cpu().numpy()
        check(all(np.isfinite(a).all() for a in result.values()),"bad score")
        return result

    def choose(self,obs,p,z):
        return self.options(p,z)[self.rule+"_0.0"].argmax(1)


def opportunity(pred,y,z):
    """Held labels only. Strict-pass/intent oracle falls back to best score if unavailable."""
    s = y[...,0]
    i = np.arange(len(s))
    win = (y[...,7]==1) & (y[...,8]==z)
    highest = s.max(1)
    ok = win.any(1)
    best_w = np.where(ok,np.where(win,s,-1.).max(1),highest)
    out = {}
    for name,v in pred.items():
        j = v.argmax(1)
        selected = s[i,j]
        hit = win[i,j]
        # Decompose the total missed PDMS, including scenes with no high-score supply.
        available = highest>=.90
        already = selected>=.90
        wasted = available & ~already
        gap = highest-selected
        chosen_top = np.argsort(-v,axis=1,kind="stable")[:,:4]
        caught = (s[i[:,None],chosen_top]>=.90).any(1)
        out[name] = dict(oracle_S=highest,has_W=ok,forced_W_cost=highest-best_w,
                         missed_top4=wasted & ~caught,reachable_top4=wasted & caught,
                         missed90_loss=gap*wasted,no90_loss=gap*~available,
                         already90_loss=gap*already,chosen_W=hit,
                         rescue_below60=gap*(available & (selected<.60)))
        np.testing.assert_allclose(gap,gap*wasted+gap*~available+gap*already,atol=1e-6)
    return out


def pool_eval(a):
    """Frozen 91/137 × 16 raw proposals. Do not load unchosen outcomes until decisions are locked."""
    rows,ref,expected,ci = rebuild.previous(a)
    p,v = rebuild.read_pool(a.folder,rows,ref)
    features = Frames(os.environ["FEATURE_LOCAL"],os.environ["NAV8"])
    def score_run(path):
        dec = Decision(path,16,a.device)
        opts = {}
        for i in range(0,len(rows),a.batch):
            tokens,state = [torch.stack(t) for t in zip(*(features(r) for r in rows[i:i+a.batch]))]
            dec.bind(tokens.repeat_interleave(2,0),state.repeat_interleave(2,0))
            plans = p[i:i+a.batch].reshape(-1,16,8,3)
            z = np.tile(rebuild.Z,(len(plans),1))
            for k,x in dec.options(plans,z).items():
                opts.setdefault(k,[]).append(x)
        return {k:np.concatenate(arr) for k,arr in opts.items()},dec.rule+"_0.0",dec.signature
    pred,primary,digest = score_run(a.run)
    names = list(pred)
    digests = {a.run.name:digest}
    for path in a.other:
        check(path.name not in digests and path.name not in pred,"duplicate reference")
        other,rule,digests[path.name] = score_run(path)
        pred[path.name] = other[rule]
    for j,arm in enumerate(rebuild.op.ARMS):
        pred["old_"+arm] = v[:,:,j].reshape(-1,16)
    with np.load(a.folder/"labels.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(f["row"],rows)
        check(f["pool"]==hashlib.sha256(p.tobytes()).hexdigest(),"label association")
        y = f["y"]
    base.validate(y)
    rebuild.match(p,v,ref,y)
    g = base.design(a.p1)[0][rows]
    z = np.tile(rebuild.Z,(2*len(rows),1))
    y = y.reshape(-1,16,9)
    detail = audit.pool(pred,y,z)
    supply = opportunity(pred,y,z)
    for name,d in supply.items():
        detail[name].update(d)
    avg = {k:{t:x.reshape(len(rows),2).mean(1) for t,x in d.items()} for k,d in detail.items()}
    levels = {k:ci(d) for k,d in avg.items()}
    for arm in rebuild.op.ARMS:
        for t,nums in expected[arm+"-16"].items():
            np.testing.assert_allclose(levels["old_"+arm][t],nums,atol=2e-5,rtol=0)
    contrasts = [(primary,k) for k in pred if k not in names] + [(k,primary) for k in names if k!=primary]
    differences,switch = {},{}
    for u,b in contrasts:
        name = u+"_minus_"+b
        differences[name] = cache.deltas(ci,avg[u],avg[b])
        delta = audit.change(pred[u],pred[b],y[...,0],z)
        switch[name] = ci({k:x.reshape(-1,2) for k,x in delta.items()})
    doc = dict(digests=digests,primary=primary,levels=levels,differences=differences,
               switch=switch,capture_pct=audit.ratios(avg,g),
               scope="Exact same 16 candidates on D0 91/137, diagnostic. No new generator calls.")
    save(a.output,doc)
    print(primary,levels[primary]["S"])


def save(path,doc):
    with path.open("x") as f:
        json.dump(doc,f,indent=1,allow_nan=False)
        f.write("\n")


def generate(a):
    import curve
    import extract
    import table
    from export_bridge import cohort
    check(0<=a.rank<a.world<=256 and a.device.type=="cuda","sharding or GPU")
    dest = a.out/f"part-{a.rank}.npz"
    check(not dest.exists() and not (a.out/"scores.npz").exists(),"existing")
    a.out.mkdir(parents=True,exist_ok=True)
    dec = Decision(a.run,a.k,a.device)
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
    digest = Decision(run,k,torch.device("cpu")).signature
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
    old = {}
    for arm in rebuild.op.ARMS:
        key = arm+"-"+str(a.k)
        _,d = delivery.load_run(a.z/"main/live"/key,rows,native,proof=proof)
        old[key] = d
        values[key] = diagnostics(d["y"],d["z"])
    if a.k==16:
        _,d = delivery.load_run(a.z/"main/live/mse-1",rows,native,proof=proof)
        values["mse-1"] = diagnostics(d["y"],d["z"])
    delivery.verified_levels(values,ci,expected)
    # Reuse the unchanged previous evaluator's ID, plan, and score checks.
    matching = {}
    primary = a.run.name
    seen = {}
    for run in [a.run,*a.other]:
        name = run.name
        check(name not in values,"duplicate")
        rec = checked_run(run,a.k,rows,native)
        seen[name] = rec
        values[name] = diagnostics(rec["y"],rec["z"])
    if a.k==16 and (a.run/"live1/scores.npz").exists():
        one = checked_run(a.run,1,rows,native)
        values[primary+".one"] = diagnostics(one["y"],one["z"])
    for name,d in {**old,**seen}.items():
        if name!=primary:
            matching[name] = delivery.same_slots(seen[primary],d)
    diffs = {k:cache.deltas(ci,values[primary],d) for k,d in values.items() if k!=primary}
    guard = {k:all(diff[t][1]>=th for t,th in (("F",-1),("W",-1),("WS",-.5)))
             for k,diff in diffs.items() if "WS" in diff}
    doc = dict(arm=primary,k=a.k,generated=512*a.k,replayed=512,levels={k:ci(v) for k,v in values.items()},
               differences=diffs,guards=guard,shared=matching,
               seconds_p50_p95=np.quantile(seen[primary]["elapsed"],[.5,.95]).tolist())
    save(a.output,doc)
    print(primary,doc["levels"][primary]["S"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=["pool","generate","score","compare"])
    p.add_argument("run",type=Path)
    p.add_argument("--k",type=int,choices=[1,16],default=1)
    p.add_argument("--other",type=Path,action="append",default=[])
    p.add_argument("--folder",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--world",type=int,default=1)
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--workers",type=int,default=14)
    p.add_argument("--batch",type=int,default=8)
    a = p.parse_args()
    a.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out = a.run/("live"+str(a.k))
    if a.stage in ("pool","compare"):
        a.z,a.p1 = Path(os.environ["Z"]),Path(os.environ["P1"])
        a.output = a.output or a.run/("pool.json" if a.stage=="pool" else f"actual-{a.k}.json")
    if a.stage=="pool":
        check(a.folder is not None,"need reconstructed candidate directory")
    {"pool":pool_eval,"generate":generate,"score":live.score,"compare":compare}[a.stage](a)
