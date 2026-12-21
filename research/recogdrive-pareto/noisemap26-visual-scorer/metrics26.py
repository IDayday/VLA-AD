"""Diagnostics on fixed 8x2 pools. Only simulated labels define pair eligibility."""
import numpy as np


def metrics(q, parts, y, parent):
    """Return 1-D contributions. Pair scores MUST be read through summary().

    Rows are pools. q/parent are normalized PDMS estimates. parts predicts
    NC,DAC,EP,TTC,comfort,DDC. y contains S, those six, F and executed request.
    Request IDs identify groups for evaluation only. A high Q is not a probability.
    """
    q, parts, y, parent = map(np.asarray, (q, parts, y, parent))
    if (q.ndim != 2 or not len(q) or q.shape[1] != 16 or parent.shape != q.shape
            or y.shape != q.shape+(9,) or parts.shape != q.shape+(6,)
            or not np.isin(y[...,8], np.arange(8)).all() or not np.isin(y[...,7], [0,1]).all()
            or any(not np.isfinite(x).all() or x.min() < 0 or x.max() > 1.00001
                   for x in (q, parts, parent, y[...,:7]))):
        raise ValueError("expected finite [N,16] scores and aligned prediction/label tables")
    i = np.arange(len(q))
    j, old = q.argmax(1), parent.argmax(1)
    s = y[...,0]
    top = s.max(1)
    chosen, before = s[i,j], s[i,old]
    supply = top >= .9
    severe = supply & (before < .6)
    mid = supply & ~severe & (before < .9)
    delta = chosen.astype(float)-before
    gap = top.astype(float)-chosen
    f = y[i,j,7]
    match = y[i,j,8] == j//2
    w = f*match
    nc,dac,ep,ttc,comfort,_ = y[i,j,1:7].astype(float).T
    gate = nc*dac
    high = q[i,j] >= .8
    failure = supply & (chosen < .6)
    out = dict(S=chosen, F=f, W=w, WS=w*chosen, W90=w*(chosen>=.9), match=match,
               changed=j!=old, changed_request=j//2!=old//2, delta=delta,
               gained=np.maximum(delta,0), given_back=np.maximum(-delta,0),
               rescue_share=severe, rescue_delta=severe*delta, mid_delta=mid*delta,
               rest_delta=~(severe|mid)*delta, rescue_to90=severe & (chosen>=.9),
               new_collapse=failure & ~severe, severe=failure, high_Q_severe=high & failure,
               high_Q_severe_loss=gap*high*failure, S90=chosen>=.9, supply90=supply,
               miss90=supply & (chosen<.9), random_S=s.astype(float).mean(1), oracle_S=top,
               regret=gap, large_loss=gap*(gap>=.30), joint_oracle=np.maximum(chosen,before),
               mae=np.abs(q-s).mean(1), bias=q[i,j]-chosen,
               gate_loss=1-gate, ttc_loss=5/12*gate*(1-ttc),
               progress_loss=5/12*gate*(1-ep), comfort_loss=2/12*gate*(1-comfort))

    a,b = np.triu_indices(16,1)
    same = a//2 == b//2

    def pairs(key, score, truth, eligible, margin):
        # Equal weight per supported scene/key, equal pairs inside that pool.
        diff = truth[:,a].astype(float)-truth[:,b]
        take = eligible & (np.abs(diff)>=margin-1e-7)
        n = take.sum(1)
        direction = np.sign(diff) * (score[:,a].astype(float)-score[:,b])
        hits = (direction > 0).astype(float) + .5*(direction==0)
        out[key] = (hits*take).sum(1)/np.maximum(1,n)
        out[key+"_support"] = n>0

    # Sub-score ordering, with conditional tests to reduce gate confounding.
    nc_ok = y[...,1]>=.999999
    gate_ok = nc_ok & (y[...,2]>=.999999)
    safe = gate_ok & (y[...,4]>=.999999)
    for name,k,mask,gap_min in (("NC",0,None,.5), ("DAC",1,None,.5), ("TTC",3,None,.5),
                                ("DAC_nc",1,nc_ok,.5), ("TTC_gate",3,gate_ok,.5),
                                ("EP",2,safe,.1)):
        eligible = True if mask is None else mask[:,a] & mask[:,b]
        pairs("pair_"+name,parts[...,k],y[...,k+1],eligible,gap_min)
    # The old parent fixes difficult comparisons even when the new model changes ranks.
    high_parent = (parent[:,a]>=.80) & (parent[:,b]>=.80)
    pairs("pair_parent80",q,s,high_parent,.30)
    # For every pair containing a >=90 and a <60 example, does Q beat the bad one?
    polar = ((s[:,a]>=.90) & (s[:,b]<.60)) | ((s[:,b]>=.90) & (s[:,a]<.60))
    pairs("pair_polar",q,s,polar,.30)
    pairs("pair_same",q,s,same,.30)
    pairs("pair_cross",q,s,~same,.30)
    return {k:np.asarray(x,dtype=float) for k,x in out.items()}


def summary(raw, logs, reference=None):
    """Each output is [point, lo, hi] x100. Average rotations/seeds first.

    Log-balanced means, then ratios for pair accuracy among supported pools.
    _support is the absolute prevalence of eligible pools even for paired
    comparisons. Zero support gives None. When >5% of resamples contain no
    support the interval is suppressed. All other intervals use valid draws.
    """
    logs = np.asarray(logs)
    if not raw or logs.ndim!=1 or not len(logs):
        raise ValueError("empty summary or malformed log ids")
    names = list(raw)
    if reference is not None and set(reference)!=set(names):
        raise ValueError("unaligned fields")
    labels,idx,count = np.unique(logs,return_inverse=True,return_counts=True)
    n = len(labels)
    projection = np.eye(n)[idx]/count
    bs = np.random.default_rng(1957).multinomial(n,np.full(n,1/n),10000)/n
    data = []
    for k in names:
        v = np.asarray(raw[k],dtype=float)
        if v.shape!=logs.shape or not np.isfinite(v).all():
            raise ValueError(k)
        if reference is not None:
            b = np.asarray(reference[k],dtype=float)
            if b.shape!=v.shape or not np.isfinite(b).all():
                raise ValueError(k)
            if k.endswith("_support"):
                if not np.array_equal(v,b):
                    raise ValueError("supports differ for "+k)
            else:
                v = v-b
        data.append(v)
    levels = projection.T @ np.column_stack(data)
    stats = np.vstack((levels.mean(0), bs@levels))*100
    d = dict(zip(names,stats.T))
    ret = {}
    for k,v in d.items():
        den = d.get(k+"_support")
        if den is not None:
            if den[0]==0:
                ret[k] = None
                continue
            mask = den>0
            v = v[mask]/den[mask]*100
        bounds = [None,None] if len(v)<9501 else np.quantile(v[1:],[.025,.975]).tolist()
        ret[k] = [float(v[0]),*bounds]
    return ret
