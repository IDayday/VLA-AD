"""Same-set evaluation. Only training code sees training targets. Only this audit sees held pools."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from scene import Predictor, ARMS, op, base, require, HERE
from assess import cache
from delivery import stats
import segments


def table(root,p1,out):
    x,p,pi,routes,y,g,sha = cache.load_panel(root,p1,None)
    with np.load(root/"pool/D0/scored.npz",allow_pickle=False) as f:
        rows = f["row"][128:]
    path = out/"panel.npz"
    if not path.exists():
        segments.build(os.environ["FEATURE_LOCAL"],os.environ["NAV8"],rows,x,path)
    return x,p,pi,routes,y,g,segments.read(path,rows,x)


def swapped(g):
    # No label or score matching. Perturbation for diagnosis only, not an executable planner.
    rng = np.random.default_rng(89231)
    return np.array([rng.choice(np.flatnonzero(g!=i)) for i in g])


def scores(heads,x,b,shift,plans=None,z=None):
    result = {}
    for name,h in heads.items():
        if isinstance(h,op.Planner):
            if plans is None:
                p = np.zeros((len(x),1,8,8,3),"f")
                vals = [base.predict(d,x,p)[:,0,:,0] for d in h.get("one")]
            else:
                vals = [base.predict(d,x,plans[:,None],z[:,None])[:,0,:,0] for d in h.get("pool")]
            result[name] = np.mean(vals,axis=0)
        else:
            result[name] = h.scores(x,b,plans,z)
            if h.source=="token":
                result[name+"_swap"] = h.scores(x,b[shift],plans,z)
    return result


def fields(y,z):
    return {k:np.asarray(v,dtype=float) for k,v in stats(y,z).items()}


def one(pred,y):
    # A class is picked before accessing any held noise. Score with 16 separate fresh keys.
    i = np.arange(len(y))
    hold = y[:,32:]
    ref = y[:,:32,:,0].mean(1).argmax(1)  # additional feedback only, never used for choice
    target = hold[...,0].mean(1)
    value = target[i,ref]
    results = {}
    for name,s in pred.items():
        z = s.argmax(1)
        d = {k:v.mean(1) for k,v in fields(hold[i,:,z],z[:,None]).items()}
        d["reference32_minus_chosen"] = value-d["S"]
        d["selected_bias"] = s[i,z]-d["S"]
        d["mae"] = abs(s-target).mean(1)
        d["agreement_ref32"] = (z==ref).astype(float)
        results[name] = d
    return results


def pool(pred,y,z):
    i = np.arange(len(y))
    s = y[...,0]
    best = s.max(1)
    oracle = fields(y[i,s.argmax(1)],z[i,s.argmax(1)])
    has = (s>=.9)
    win = has & (y[...,7]==1) & (y[...,8]==z)
    records = {}
    for name,v in pred.items():
        order = np.argsort(-v,axis=1,kind="stable")
        j = order[:,0]
        picked = z[i,j]
        same = z==picked[:,None]
        bc = np.where(same,s,-np.inf).max(1)
        first = same.argmax(1)
        d = fields(y[i,j],picked)
        d.update(class_loss=best-bc,within_loss=bc-d["S"],regret=best-d["S"],
                 vs_first_same=s[i,j]-s[i,first],selected_bias=v[i,j]-d["S"],
                 mae=abs(v-s).mean(1),supply90=has.any(1),supplyW90=win.any(1),
                 miss90=has.any(1)&~has[i,j],missW90=win.any(1)&~win[i,j],
                 avoidable_zero=has.any(1)&(s[i,j]==0),
                 avoidable_low=has.any(1)&(s[i,j]<.6),
                 large_loss=np.where(best-d["S"]>=.30,best-d["S"],0.))
        for k in (2,4,8):
            shortlist = s[i[:,None],order[:,:k]]
            d[f"top{k}_ceiling"] = shortlist.max(1)
            d[f"top{k}_miss90"] = has.any(1) & (shortlist.max(1)<.9)
        costs = ("gate_loss","progress_loss","ttc_loss","comfort_loss")
        for t in costs:
            d["net_"+t] = d[t]-oracle[t]
        np.testing.assert_allclose(sum(d["net_"+t] for t in costs),d["regret"],atol=4e-6,rtol=0)
        np.testing.assert_allclose(d["class_loss"]+d["within_loss"],d["regret"],atol=2e-6,rtol=0)
        records[name] = {k:np.asarray(a,dtype=float) for k,a in d.items()}
    return records


def change(a,b,s,z):
    """Swap only winning class or only within-class rule. Symmetric two-factor identity."""
    i = np.arange(len(s))
    def switched(p,q):
        label = z[i,p.argmax(1)]
        j = np.where(z==label[:,None],q,-np.inf).argmax(1)
        return s[i,j]
    aa,ab,ba,bb = switched(a,a),switched(a,b),switched(b,a),switched(b,b)
    c = .5*((aa-ba)+(ab-bb))
    w = .5*((aa-ab)+(ba-bb))
    np.testing.assert_allclose(c+w,aa-bb,atol=2e-6,rtol=0)
    return dict(class_change=c,within_change=w,total=aa-bb)


def contrasts(names,ref):
    pairs = [(m,ref) for m in names if m not in (ref,"old_rank","old_direct","old_mse") and not m.endswith("_swap")]
    pairs += [("token_"+a,"global_"+a) for a in ("mse","direct","part")]
    pairs += [(s+"_"+a,s+"_mse") for s in ("token","global") for a in ("direct","part")]
    pairs += [(m,m+"_swap") for m in names if m.startswith("token_") and not m.endswith("_swap")]
    pairs += [("old_direct","old_mse"),("old_rank","old_mse"),("token_mse","state_mse")]
    return [(a,b) for a,b in pairs if a in names and b in names]


def summary(values,g,ref):
    ci = cache.ci_fn(g)
    levels = {m:ci(row) for m,row in values.items()}
    diffs = {a+"_minus_"+b:cache.deltas(ci,values[a],values[b]) for a,b in contrasts(values,ref)}
    for method in ("direct","part"):
        quartet = ["token_"+method,"global_"+method,"token_mse","global_mse"]
        if all(m in values for m in quartet):
            a,b,c,d = [values[m] for m in quartet]
            diffs["interaction_"+method] = ci({k:a[k]-b[k]-c[k]+d[k] for k in ("S","W90","F","P","TTC")})
    return dict(levels=levels,differences=diffs)


def ratios(values,g):
    # Ratio of log-balanced means, cluster bootstrap with the same resampling across arms.
    _,ii,counts = np.unique(g,return_inverse=True,return_counts=True)
    n = len(counts)
    mat = (np.eye(n)[ii]/counts).T
    weights = np.random.default_rng(1957).multinomial(n,np.ones(n)/n,10000)/n
    def ratio(x,y):
        x,y = mat@x,mat@y
        den = weights@y
        if y.sum()<=0 or (den<=0).any():
            return None
        return (100*np.r_[x.sum()/y.sum(),np.quantile((weights@x)/den,[.025,.975])]).tolist()
    return {k:dict(S90=ratio(d["S90"],d["supply90"]),W90=ratio(d["W90"],d["supplyW90"]))
            for k,d in values.items()}


def run(inputs,old,models,arms,check=True):
    x,p,pi,routes,y,g,b = inputs
    shift = swapped(g)
    legacy = {"old_"+a:op.Planner(old,a) for a in op.ARMS} if old else {}
    def heads(kind):
        return {**legacy,**{name:Predictor(models,name,kind) for name in arms}}
    hv = heads("one")
    decisions = scores(hv,x,b,shift)
    a = one(decisions,y)
    doc = {"one":summary(a,g,"old_mse")}
    hp = heads("pool")
    pools,changes = [],[]
    for r in range(cache.REPS):
        key,z = cache.slots(pi,routes["D0"],16,"equal",r)
        ix = (np.arange(len(x))[:,None],key,z)
        pred = scores(hp,x,b,shift,p[ix],z)
        yy = y[ix]
        pools.append(pool(pred,yy,z))
        changes.append({m+"_minus_"+k:change(pred[m],pred[k],yy[...,0],z)
                        for m,k in contrasts(pred,"old_direct")})
    def aggregate(ls):
        return {m:{j:np.mean([d[m][j] for d in ls],axis=0) for j in ls[0][m]} for m in ls[0]}
    avg = aggregate(pools)
    doc["pool16"] = summary(avg,g,"old_direct")
    doc["pool16"]["capture_pct"] = ratios(avg,g)
    ci = cache.ci_fn(g)
    doc["pool16"]["switch"] = {k:ci(v) for k,v in aggregate(changes).items()}
    if check:
        archive = json.loads((HERE.parent/"noisemap21-direct-results/cache.json").read_bytes())
        for k in ("one","pool16"):
            for arm in op.ARMS:
                orig = archive[k]["levels"][arm]
                rec = doc[k]["levels"]["old_"+arm]
                for t in orig:
                    np.testing.assert_allclose(rec[t],orig[t],rtol=0,atol=2e-5,err_msg=k+" "+arm+" "+t)
    return doc


def curves(models,arms):
    out = {}
    for kind in op.KINDS:
        for arm in arms:
            for seed in op.SEEDS:
                key = f"{kind}-{arm}-{seed}"
                with np.load(models/(key+".npz"),allow_pickle=False) as f:
                    curve = f["curve"]
                    ep = int(f["epoch"])
                    require(ep==1+max(range(len(curve)),key=lambda i:(curve[i,0],-curve[i,1])),
                            "selection mismatch")
                    out[key] = dict(epoch=ep,validation_S_MSE_train_loss=curve.tolist())
    return out


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    for name in ("new","p1","z","out"):
        ap.add_argument(name,type=Path)
    ap.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a = ap.parse_args()
    doc = run(table(a.new,a.p1,a.out),a.z/"main/models/top1",a.out/"models",a.arms)
    doc["fitting"] = curves(a.out/"models",a.arms)
    with (a.out/"audit.json").open("x") as f:
        json.dump(doc,f,indent=1,allow_nan=False)
        f.write("\n")
    for k in ("one","pool16"):
        print(k,{m:round(row["S"][0],3) for m,row in doc[k]["levels"].items()})
