"""Offline V1-tie audit using the private oracle26 cache. Does not train or score a model."""
import argparse
import json
from pathlib import Path
import numpy as np


def dp(nodes, edges, masks):
    """nodes[t] is [tied candidates, (V2 unary, weight on incoming EC)]."""
    acc = None
    back = []
    for t, ((u,c), mask) in enumerate(zip(nodes,masks)):
        if not mask.any():
            raise ValueError("empty feasible set")
        if t == 0:
            current = u
            back.append(None)
        else:
            z = acc[:,None] + c[None,:]*edges[t]
            back.append(z.argmax(0))
            current = u + z.max(0)
        acc = np.where(mask,current,-np.inf)
    k = int(acc.argmax())
    pos = [k]
    for pred in back[:0:-1]:
        k = int(pred[k])
        pos.append(k)
    return np.array(pos[::-1])


def stats(nodes, edges, position):
    unary = ec = passed = 0.
    for t, j in enumerate(position):
        u,c = nodes[t]
        unary += u[j]
        if t:
            ok = float(edges[t][position[t-1],j])
            ec += c[j]*ok
            passed += ok
    return np.array([unary+ec, unary, ec, passed])


def audit_run(nodes, edges, classes, rng, repeats):
    """Positions are local to each V1-max tie set. No comparison across split boundaries."""
    anchor = np.array([u.argmax() for u,_ in nodes])
    all_ok = [np.ones(len(u),bool) for u,_ in nodes]
    full = dp(nodes,edges,all_ok)
    out = dict(first=stats(nodes,edges,np.zeros(len(nodes),int)),
               unary=stats(nodes,edges,anchor), free=stats(nodes,edges,full))
    counts = dict(frames=len(nodes),edges=len(nodes)-1,
                  ties=sum(len(u)>1 for u,_ in nodes),
                  free_position_changes=int((anchor!=full).sum()))
    for name, seq in classes.items():
        group = [z==z[j] for z,j in zip(seq,anchor)]
        lock = dp(nodes,edges,group)
        out[name+"_locked"] = stats(nodes,edges,lock)
        counts[name+"_multi"] = sum(not a.all() for a in group)
        counts[name+"_free_label_changes"] = sum(int(z[j]!=z[k]) for z,j,k in zip(seq,anchor,full))
        # A random admissible subset, equal in size and always containing the unary choice.
        rand = []
        for _ in range(repeats):
            subset = []
            for j,g in zip(anchor,group):
                if g.all() or g.sum()==1:
                    subset.append(g)
                else:
                    a = np.zeros_like(g)
                    a[j] = True
                    a[rng.choice(np.flatnonzero(~a),size=int(g.sum()-1),replace=False)] = True
                    subset.append(a)
            rand.append(stats(nodes,edges,dp(nodes,edges,subset)))
        out[name+"_random_size_matched"] = np.mean(rand,axis=0)
    return counts,out


def make_run(ids, bits, cursor, off, v1, factors, labels):
    edges,nodes,chosen = [],[],[]
    last,prev = None,None
    for t,i in enumerate(ids):
        start,end = int(off[i]),int(off[i+1])
        size = end-start
        s = v1[start:end]
        idx = np.flatnonzero(s==s.max())
        if t:
            n = size*prev
            stop = cursor+(n+7)//8
            raw = np.unpackbits(bits[cursor:stop], count=n).reshape(prev,size)
            edges.append(raw[np.ix_(last,idx)])
            cursor = stop
        else:
            edges.append(None)
        chosen.append(idx+start)
        x = factors[chosen[-1]].astype(float)
        mult = x[:,:4].prod(1)/(16 if t else 14)
        nodes.append((mult*(x[:,4:] @ np.array([5.,5.,2.,2.])), 2*mult if t else mult*0))
        last,prev = idx,size
    return nodes, edges, {k:[v[ix] for ix in chosen] for k,v in labels.items()}, cursor


def value_of_reference(payoff, labels):
    """Uniform previous V1 ties. The table reuses a LOGGED current state for all references.
    Free, one fixed class with adaptive execution, or one fixed trajectory.
    """
    fixed = payoff.mean(0).max()
    free = payoff.max(1).mean()
    if payoff.shape[0]==1 or payoff.shape[1]==1:
        return np.array([fixed, fixed, fixed, 0., 0.])
    classes = np.unique(labels)
    # Row maxima over trajectories in each class, followed by a single class choice.
    per_class = np.stack([payoff[:,labels==z].max(1) for z in classes],axis=1)
    fixed_class = per_class.mean(0).max()
    # A fixed representative for each class. Ties in mean broken by bank order.
    rep = [np.flatnonzero(labels==z)[payoff[:,labels==z].mean(0).argmax()] for z in classes]
    route_only = payoff[:,rep].max(1).mean()-fixed
    no_shared_best_class = float(free>fixed_class+1e-10)
    return np.array([fixed,fixed_class,free,route_only,no_shared_best_class])


def information(nodes,edges,classes,rng,repeats):
    out = {}
    for t in range(1,len(nodes)):
        u,c = nodes[t]
        score = u[None,:]+edges[t]*c[None,:]
        for name,seq in classes.items():
            z = seq[t]
            value = value_of_reference(score,z)
            null = value
            if len(z)>1 and score.shape[0]>1 and value[2]-value[0]>1.e-12 and len(np.unique(z))>1:
                null = np.mean([value_of_reference(score,rng.permutation(z)) for _ in range(repeats)],0)
            for suffix,vec in (("", value),("_shuffled", null)):
                k = name+suffix
                out[k] = out.get(k,0)+vec
    return out


def report(counts, scores, info=None):
    n,m = counts["frames"],counts["edges"]
    totals = {k:dict(epdms=100*v[0]/n,unary=100*v[1]/n,weighted_EC=100*v[2]/n,
                     raw_EC_pct=(100*v[3]/m if m else None)) for k,v in scores.items()}
    a,b,c = (totals[k]["epdms"] for k in ("first","unary","free"))
    delta = dict(unary_choice_minus_first=b-a, free_minus_unary=c-b, free_minus_first=c-a)
    for name in ("execution","main"):
        r = totals[name+"_locked"]["epdms"]
        if not b-1e-7 <= r <= c+1e-7:
            raise ValueError("nested set ordering")
        delta[name] = dict(within=r-b,unlock=c-r,
                           lock_minus_random=r-totals[name+"_random_size_matched"]["epdms"])
    pair = {}
    for name,values in (info or {}).items():
        fixed,locked,free,only,need = 100*values/m
        pair[name] = dict(fixed=fixed,fixed_class=locked,free=free,
                          class_needed=free-locked,within_fixed_class=locked-fixed,
                          reference_gain=free-fixed,route_only_gain=only,
                          no_shared_best_class_pct=need)
    return dict(counts=counts,levels=totals,gaps=delta,pairwise_reference=pair)


def run(a):
    def read(path):
        return np.load(path, mmap_mode="r", allow_pickle=False)
    def design(k):
        return read(a.p1/"design"/(k+".npy"))
    off = read(a.nav8/"offset.npy")
    labels = dict(execution=design("label"), main=read(a.nav8/"intent.npy"))
    split = design("split")
    scores = read(a.v1)[:,0].astype("f8")
    with np.load(a.oracle/"inputs.npz",allow_pickle=False) as pack:
        factors = pack["M"]
    if (len(off)!=len(split)+1 or len(scores)!=off[-1] or factors.shape!=(len(scores),8)
        or any(len(z)!=len(scores) for z in labels.values()) or (np.diff(off)<=0).any()
        or not np.isfinite(scores).all() or not np.isfinite(factors).all() or a.repeats<1):
        raise ValueError("expected aligned full bank with eight V2 factors")
    groups = json.loads(a.manifest.read_bytes())["segments"]
    seen = np.zeros(len(split),int)
    cnt, stats_by_split, info = [{},{}], [{},{}], [{},{}]
    for k in range(0,len(groups),24):
        with np.load(a.oracle/"edges"/f"{k:05}.npz",allow_pickle=False) as f:
            bits,rows = f["bits"],f["idx"]
        cursor = ptr = 0
        for j,grp in enumerate(groups[k:k+24]):
            ids = np.asarray(grp["ids"],dtype=int)
            part = int(split[ids[0]])
            if part not in (0,1) or not (split[ids]==part).all() or not np.array_equal(rows[ptr:ptr+len(ids)],ids):
                raise ValueError("segment rows or split")
            np.add.at(seen,ids,1)
            ptr += len(ids)
            nodes,edges,classes,cursor = make_run(ids,bits,cursor,off,scores,factors,labels)
            counts,results = audit_run(nodes,edges,classes,np.random.default_rng([1957,k+j]),a.repeats)
            pair = information(nodes,edges,classes,np.random.default_rng([2759,k+j]),a.repeats)
            for src,dest in [(counts,cnt[part]),(results,stats_by_split[part]),(pair,info[part])]:
                for key,v in src.items():
                    dest[key] = dest.get(key,0)+v
        if ptr!=len(rows) or cursor!=len(bits):
            raise ValueError("edge block boundary")
    if not (seen==1).all():
        raise ValueError("incomplete segments")
    return {key:report(cnt[i],stats_by_split[i],info[i]) for i,key in enumerate(("train","val"))}


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for k in ("p1","nav8","oracle","manifest","v1"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--repeats",type=int,default=5)
    a = p.parse_args()
    print(json.dumps(dict(scope="Offline frame-weighted V2 over V1-max ties. "
                          "Different labels are not necessarily different driving decisions. "
                          "Label changes refer to one optimizer; unlock measures necessity.",
                          random_repeats=a.repeats, panels=run(a)),indent=2,allow_nan=False))
