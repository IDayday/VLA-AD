"""Isolated offline evaluation. Never import the simulator's replay module here."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from optimize import Planner, ARMS, OLD, base

sys.modules.setdefault("ranker", base)
spec = importlib.util.spec_from_file_location("selection_cache", OLD/"replay.py")
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)


def summarize(observations,logs):
    ci = cache.ci_fn(logs)
    a = observations["direct"]
    report = dict(levels={k:ci(d) for k,d in observations.items()},
                  direct_minus={k:cache.deltas(ci,a,d) for k,d in observations.items() if k!="direct"})
    if "mse_error" in observations:
        report["stopping_only"] = cache.deltas(ci,observations["mse"],observations["mse_error"])
    return report


def shots(x,p,pi,routes,y,logs,heads,verify=True):
    n = len(pi)
    rows = np.arange(n)
    held = {}
    for name in ("D0","FullR","V3"):
        z = routes[name]
        held[name] = cache.metrics(y[rows,32:,z],z[:,None])
    for name,planner in heads.items():
        z = planner.intent(x)
        held[name] = cache.metrics(y[rows,32:,z],z[:,None])
    out = {"one":summarize(held,logs)}
    if verify:
        archived = json.loads((base.DATA/"robust.json").read_bytes())['levels']
        scores = json.loads((base.DATA/"D0-discovery.json").read_bytes())["panels"]["D0"]
        for name in ("D0","FullR","V3"):
            np.testing.assert_allclose(out["one"]["levels"][name]["S"][0],
                                       archived[name]["S"][0],rtol=0,atol=1e-6)
    for k in (8,16):
        records = {}
        for seed in range(cache.REPS):
            keys,z = cache.slots(pi,routes['D0'],k,"equal",seed)
            ix = (rows[:,None],keys,z)
            plans = p[ix]
            # All decisions locked before outcome lookup. Same slots for all learned selectors.
            idx = {name:planner.choose(x,plans,z) for name,planner in heads.items()}
            pool = y[ix]
            s = pool[...,0]
            idx["oracle_S"] = s.argmax(1)
            idx["oracle_R"] = (s*pool[...,7]).argmax(1)
            for name,j in idx.items():
                which = z[rows,j]
                d = cache.metrics(pool[rows,j],which)
                best = np.where(z==which[:,None],s,-np.inf).max(1)
                d.update(class_loss=s.max(1)-best,within_loss=best-d["S"],regret=s.max(1)-d["S"])
                np.testing.assert_allclose(d["regret"],d["class_loss"]+d["within_loss"],atol=1e-6)
                records.setdefault(name,[]).append(d)
            for name in ("D0","V3","FullR"):
                v = routes[name]
                records.setdefault(name,[]).append(cache.metrics(y[rows,keys[:,0],v],v))
        avg = {name:{metric:np.mean([d[metric] for d in ds],0) for metric in ds[0]}
               for name,ds in records.items()}
        t = summarize(avg,logs)
        out[f"pool{k}"] = t
        if verify:
            np.testing.assert_allclose(t["levels"]["oracle_R"]["R"][0],
                                       scores[str(k)]["equal"]["pool"][0],rtol=0,atol=1e-6)
    return out


def archive_eval(root,p1,models):
    heads = {arm+suffix:Planner(models/rule,arm)
             for rule,suffix in (("top1",""),("error","_error")) for arm in ARMS}
    return shots(*cache.load_panel(root,p1,None)[:6],heads)


def fresh_eval(root,p1,live,k):
    # Reproduce exactly the old 91/137 direct comparisons in the same rows.
    proof = json.loads((base.DATA/"fitting.json").read_bytes())["matched"]["archive"]
    with np.load(root/"direct/D0/scores.npz",allow_pickle=False) as a:
        rows = a["row"]
        base.require(len(rows)==len(set(rows))==256 and a["sha"]==proof,"direct panel")
        np.testing.assert_array_equal(a["keys"],[91,137])
        conditions = {}
        for arm in ("D0","V3","FullR"):
            j = a["names"].tolist().index(arm)
            z = a["z"][:,j,None]
            conditions[arm] = cache.metrics(a["y"][:,j],z)
            if arm=="D0":
                native = z
    for arm in ARMS:
        with np.load(live/f"{arm}-{k}/scores.npz",allow_pickle=False) as a:
            ii = base.at(a["row"],rows)
            base.require(a["arm"]==arm and a["k"]==k and a["sha"]==proof,"wrong direct arm")
            np.testing.assert_array_equal(a["keys"],[91,137])
            np.testing.assert_array_equal(a["native"][ii],np.repeat(native,2,axis=1))
            y = a["y"][ii]
            base.validate(y)
            conditions[arm] = cache.metrics(y,a["z"][ii])
    g,split = base.design(p1)
    base.require((split[rows]==1).all() and len(set(g[rows]))==13,"direct logs")
    result = summarize(conditions,g[rows])
    old = json.loads((base.DATA/"single.json").read_bytes())["levels"]
    for arm in ("V3","D0","FullR"):
        np.testing.assert_allclose(result["levels"][arm]["S"][0],old[arm]["S"][0],atol=1e-6,rtol=0)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for arg in ("archive","p1","source","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--live-k",type=int,choices=(1,8,16))
    a = parser.parse_args()
    if a.live_k:
        doc = fresh_eval(a.archive,a.p1,a.source,a.live_k)
    else:
        doc = archive_eval(a.archive,a.p1,a.source)
    with a.output.open("x") as f:
        json.dump(doc,f,indent=1,allow_nan=False)
        f.write("\n")
    print(a.output)
