"""Frozen-candidate replay. Only first 32 keys may form pools, last 16 measure redraws.
Each candidate is scored independently; a policy only accesses its budgeted slots.
"""
import argparse
from pathlib import Path
import json
import numpy as np
from ranker import DATA, MODES, NAMES, at, design, predict, read_shards, require, validate

REPS = 4


def load_panel(root, p1, fair):
    proof = json.loads((DATA / "fitting.json").read_bytes())["matched"]
    folder = root / "pool/D0"
    with np.load(folder/"scored.npz",allow_pickle=False) as a:
        require(a["sha"].item() == proof["archive"], "pool weights")
        rows = a["row"]
        np.testing.assert_array_equal(a["keys"],np.arange(715200,715248))
        pi, y = a["pi"][128:], a["y"][128:]
    ids = rows[128:]
    require(len(ids)==256 and len(set(rows))==384 and y.shape==(256,48,8,9), "panel shape")
    validate(y)
    pieces = []
    for rank in range(16):
        with np.load(folder/f"{rank}.npz",allow_pickle=False) as d:
            np.testing.assert_array_equal(d["keys"],np.arange(715200,715248))
            require(d["sha"].item()==proof["archive"],"shard weights")
            pieces.append((d["row"],d["p"],d["pi"]))
    original, plans, probs = [np.concatenate(t) for t in zip(*pieces)]
    ii = at(original,ids)
    np.testing.assert_array_equal(probs[ii],pi)
    require(plans.shape==(384,384,8,3) and np.isfinite(plans).all(),"pool poses")
    p = plans[ii].reshape(256,48,8,8,3)[:,:32]
    obs = read_shards(root/"full","held",proof["frozen"])
    ix = at(obs["row"],ids)
    np.testing.assert_allclose(obs["pi"][ix],pi,atol=1e-5,rtol=0)
    x = np.column_stack([obs["x"][ix],obs["pi"][ix]]).astype("f")
    g, split = design(p1)
    require((split[ids]==1).all() and len(np.unique(g[ids]))==13
            and not set(g[ids]) & set(g[split==0]), "validation split or logs")
    routes = {}
    paths = [root/"routes.npz"]
    if fair:
        paths.append(fair/"locked/routes.npz")
    for path in paths:
        with np.load(path,allow_pickle=False) as d:
            require(d["sha"].item()==proof["frozen"], "route weights")
            ix = at(d["row"],ids)
            for k in d.files:
                if k in ("row","sha"):
                    continue
                z = d[k][ix]
                require(z.shape==(len(ids),) and z.dtype.kind in "iu" and ((z>=0)&(z<8)).all(),k)
                if k in routes:
                    if not np.array_equal(routes[k],z):
                        routes["fair_"+k] = z
                else:
                    routes[k] = z
    np.testing.assert_array_equal(pi.argmax(1),routes["D0"])
    pi = pi.astype(float)
    return x,p,pi/pi.sum(1,keepdims=True),routes,y,g[ids],proof["frozen"]


def score_cache(models,x,p,sha):
    # No y, realized labels, other candidates, key number or simulation metadata in predict().
    result = {}
    for mode in MODES:
        preds = []
        for seed in (19,37,71):
            with np.load(models/f"{mode}-{seed}.npz",allow_pickle=False) as a:
                doc = dict(a)
            require(doc["sha"].item()==sha and doc["mode"].item()==mode and doc["seed"]==seed,
                    "ranker source")
            preds.append(np.concatenate([predict(doc,x[j:j+8],p[j:j+8]) for j in range(0,len(x),8)]))
        result[mode] = np.mean(preds,axis=0)
        require(np.isfinite(result[mode]).all(),"prediction")
    return result


def slots(pi,base,k,policy,seed):
    n = len(pi)
    order = np.random.default_rng(1119+seed).random((n,32)).argsort(1)[:,:k]
    if policy=="equal":
        require(k in (8,16,32),"equal requires multiple of eight")
        z = np.tile(np.repeat(np.arange(8),k//8),(n,1))
    elif policy in ("top3","anchor"):
        # Match stage 0C largest remainder allocation, including zero quotas.
        best = np.argsort(-pi,kind="stable",axis=1)[:,:3]
        prob = np.take_along_axis(pi,best,axis=1)
        ideal = k*prob/prob.sum(1,keepdims=True)
        count = np.floor(ideal).astype(int)
        rank = np.argsort(-(ideal-count),axis=1,kind="stable")
        count += np.argsort(rank,axis=1) < k-count.sum(1,keepdims=True)
        z = np.repeat(best.ravel(),count.ravel()).reshape(n,k)
        if policy=="anchor":
            # Preserve the largest-remainder multiset when possible. Include V3 on key 0.
            i = np.arange(n)
            first = (z==base[:,None]).argmax(1)
            j = np.where((z==base[:,None]).any(1),first,k-1)
            z[i,j] = z[:,0].copy()
            z[:,0] = base
    elif policy=="repeat":
        z = np.repeat(base[:,None],k,1)
    else:
        raise ValueError(policy)
    return order,z


def decide(scores,z,pi,anchor=False):
    """Return indices inside a charged pool without receiving measured scores."""
    n,k = z.shape
    require(all(v.shape==(n,k,len(NAMES)) for v in scores.values()),"charged slots")
    # For the intent head, all members of one request are tied. Always take the first.
    choices = {m:v[...,0].argmax(1) for m,v in scores.items()}
    choices["rank_R"] = scores["rank"][...,1].argmax(1)
    choices["prior"] = np.take_along_axis(pi,z,axis=1).argmax(1)
    # Counterfactual control. Preserve the ranker's predicted best class but use its first plan.
    cls = z[np.arange(n),choices["rank"]]
    choices["first_in_rank_class"] = (z==cls[:,None]).argmax(1)
    if anchor:
        # Index zero holds the V3 plan. Only compare prediction-time measurements.
        q = scores["rank"]
        legal = (q[:,:,[2,4,5,6]] >= q[:,0:1,[2,4,5,6]]).all(2)
        choices["keep_checks"] = np.where(legal,q[...,0],-np.inf).argmax(1)
    return choices


def metrics(y,z):
    s,nc,dac,p,ttc,_,_,f,b = np.moveaxis(y,-1,0)
    w = f*(b==z)
    return dict(S=s,R=s*f,F=f,NC=nc,DAC=dac,TTC=ttc,P=p,W=w,WS=w*s,W90=w*(s>=.90))


def ci_fn(logs):
    labels,ii,count = np.unique(logs,return_inverse=True,return_counts=True)
    proj = np.eye(len(labels))[ii]/count
    n = len(labels)
    bs = np.random.default_rng(1957).multinomial(n,np.ones(n)/n,10000)/n
    def ci(values):
        arr = np.column_stack([v.reshape(len(logs),-1).mean(1) for v in values.values()])
        level = proj.T @ arr
        stats = np.vstack([level.mean(0),np.quantile(bs@level,[.025,.975],axis=0)])
        return dict(zip(values, (stats.T*100).tolist()))
    return ci


def deltas(ci,a,b):
    return ci({k:a[k]-b[k] for k in a if k in b})


def panel(preds,pi,routes,y,logs,check_archive=True):
    n = len(pi)
    I = np.arange(n)
    ci = ci_fn(logs)
    hold = y[:,32:]
    chosen = dict(routes)
    chosen["intent_S"] = preds["intent"][:,0,:,0].argmax(1)
    chosen["intent_R"] = preds["intent"][:,0,:,1].argmax(1)
    tables = {k:metrics(hold[I,:,z],z[:,None]) for k,z in chosen.items()}
    single = {k:{"levels":ci(v),"vs_V3":deltas(ci,v,tables["V3"])} for k,v in tables.items()}
    report = {"one_call_held16":single,"pools":{}}
    if check_archive:
        old = json.loads((DATA/"D0-discovery.json").read_bytes())["panels"]["D0"]
        archived = json.loads((DATA/"robust.json").read_bytes())["levels"]
        for name in ("V3", "D0", "FullR", "H2"):
            for metric in ("S","F","W","R"):
                np.testing.assert_allclose(single[name]["levels"][metric][0],
                                           archived[name][metric][0],atol=1e-6,rtol=0)
    for k in (4,8,16,32):
        for policy in ("repeat","top3","equal","anchor"):
            if policy=="equal" and k==4:
                continue
            results = {}
            for seed in range(REPS):
                key,z = slots(pi,routes["V3" if policy=="anchor" else "D0"],k,policy,seed)
                ix = (I[:,None],key,z)
                choices = decide({m:v[ix] for m,v in preds.items()},z,pi,policy=="anchor")
                # Only after locking all choices, gather actual outcomes and hindsight maxima.
                pool = y[ix]
                s,f = pool[...,0],pool[...,7]
                choices.update(oracle_S=s.argmax(1),oracle_R=(f*s).argmax(1))
                best = s.max(1)
                has_w90 = ((s*f>=.90) & (pool[...,8]==z)).any(1)
                for name,j in choices.items():
                    doc = metrics(pool[I,j],z[I,j])
                    within = z == z[I,j,None]
                    best_in_class = np.where(within,s,-np.inf).max(1)
                    doc["class_loss_S"] = best-best_in_class
                    doc["within_loss_S"] = best_in_class-doc["S"]
                    doc["regret_S"] = best-doc["S"]
                    np.testing.assert_allclose(doc["class_loss_S"]+doc["within_loss_S"],
                                               doc["regret_S"], atol=1e-6)
                    doc["regret_R"] = (s*f).max(1)-doc["R"]
                    doc["miss_good"] = ((s*f).max(1)>=.90) & (doc["R"]<.90)
                    doc["hit_good"] = doc["R"]>=.90
                    doc["miss_W90"] = has_w90 & (doc["W90"]==0)
                    results.setdefault(name,[]).append(doc)
                for name in ("D0","FullR","V3"):
                    v = routes[name]
                    results.setdefault("one_"+name,[]).append(metrics(y[I,key[:,0],v],v))
            avg = {m:{t:np.mean([a[t] for a in reps],0) for t in reps[0]}
                   for m,reps in results.items()}
            level = {m:ci(v) for m,v in avg.items()}
            if check_archive and k>=8 and policy!="anchor":
                np.testing.assert_allclose(level["oracle_R"]["R"][0],
                                           old[str(k)][policy]["pool"][0],atol=1e-6,rtol=0)
            contrasts = {m:deltas(ci,avg["rank"],avg[m])
                         for m in ("one_V3","one_FullR","trajectory","intent","first_in_rank_class")}
            if policy=="anchor":
                contrasts["keep_checks"] = deltas(ci,avg["rank"],avg["keep_checks"])
                contrasts["guard_vs_V3"] = deltas(ci,avg["keep_checks"],avg["one_V3"])
            for name,record in level.items():
                if name.startswith("one_"):
                    continue
                den = record["hit_good"][0]+record["miss_good"][0]
                record["conditional_capture_pct"] = 100*record["hit_good"][0]/den if den else None
                wden = record["W90"][0]+record["miss_W90"][0]
                record["conditional_W90_pct"] = 100*record["W90"][0]/wden if wden else None
            report["pools"][f"{policy}_{k}"] = dict(levels=level,rank_minus=contrasts)
    return report


def main():
    ap = argparse.ArgumentParser()
    for key in ("archive","p1","models","output"):
        ap.add_argument(key,type=Path)
    ap.add_argument("--fair",type=Path)
    args = ap.parse_args()
    x,p,pi,routes,y,g,sha = load_panel(args.archive,args.p1,args.fair)
    preds = score_cache(args.models,x,p,sha)
    report = panel(preds,pi,routes,y,g)
    report["scope"] = "D0-200 / 256 frames / 13 logs / 4 permutations. All scores x100."
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=1,allow_nan=False)
        f.write("\n")
    print("equal_16 rank",report["pools"]["equal_16"]["levels"]["rank"]["S"])


if __name__=="__main__":
    main()
