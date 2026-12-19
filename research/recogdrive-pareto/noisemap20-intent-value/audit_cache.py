"""Use the unmodified private 145-slot e20 curve layout. No training or new GPU requests.

Only fold 2 has two distinct control keys. The last 64 slots repeat 0..7
eight times with fresh noise per slot, independent of the first 16 controls.
They share noise with routed slots 17:81, which must NOT be used for testing
a choice made using the last 64. Only log-aggregated results leave this script.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return {k:data[k] for k in ("row","fold","turn","pi","score","F","y")}


def check_scores(s, f):
    require(np.isfinite(s).all() and s.min() >= -1e-6 and s.max() <= 1.000001,
            "invalid normalized scores")
    require(np.isin(f,[False,True]).all(), "nonbinary F")
    np.testing.assert_array_equal((s[..., [1,2,4,5,6]]>=.999999).all(-1), f)
    pdms = s[...,1]*s[...,2]*(5*s[...,3]+5*s[...,4]+2*s[...,5])/12.
    np.testing.assert_allclose(pdms, s[...,0], atol=1e-6, rtol=0)


def pick(s, f, y, z):
    n, keys = s.shape[:2]
    rows, k = np.arange(n)[:,None], np.arange(keys)[None,:]
    iz = np.broadcast_to(z[:,None], (n,keys)) if z.ndim == 1 else z
    a, ok = s[rows,k,iz], f[rows,k,iz]
    hit = y[rows,k,iz] == iz
    x = dict(PDMS=a[...,0], F=ok, progress=a[...,3], NC=a[...,1], DAC=a[...,2],
             TTC=a[...,4], R=a[...,0]*ok, pass90=ok & (a[...,0]>=.9),
             pass_below80=ok & (a[...,0]<.8), request_match=hit, pass_match=ok & hit,
             chosen_slow=iz==0)
    return {m:v.mean(1) for m,v in x.items()}, ok


def report(data, group, turn, donor=None, baseline=None, draws=10000):
    n0 = len(data["row"])
    require(len(np.unique(data["row"]))==n0,"duplicate scene")
    use = (data["fold"]==2) & (data["turn"]==turn)
    rows = data["row"][use]
    n = len(rows)
    require(n>0 and rows.min()>=0 and rows.max()<len(group),"empty or out of range")
    for other in [donor,baseline]:
        if other is not None:
            for k in ("row","fold","turn"):
                np.testing.assert_array_equal(data[k],other[k])
    def choice(d):
        p = d["pi"][use]
        require(p.shape==(n,8) and (p>=0).all() and np.isfinite(p).all(),"bad route")
        np.testing.assert_allclose(p.sum(-1),1,atol=1e-5)
        return p.argmax(-1)
    def unpack(d, width):
        s, f, y = (d[k][use] for k in ("score","F","y"))
        require(s.shape==(n,width,7) and f.shape==y.shape==(n,width)
                and np.isin(y,np.arange(8)).all(),"unexpected slots or labels")
        check_scores(s, f)
        return (s[:, :16].reshape(n,2,8,7),f[:, :16].astype(bool).reshape(n,2,8),
                y[:, :16].reshape(n,2,8))
    s,f,y = unpack(data,145)
    z = choice(data)
    g = np.unique(group[rows],return_inverse=True)[1].ravel()
    logs = g.max().item()+1
    counts = np.bincount(g)
    idx = np.random.default_rng(1957).integers(logs,size=(draws,logs))
    def interval(v):
        per = np.bincount(g, weights=v)/counts
        lo,hi = np.quantile(per[idx].mean(1),[.025,.975])
        return [float(per.mean()),float(lo),float(hi)]
    ref, old_ok = pick(s,f,y,z)
    result = dict(frames=n,logs=logs, unit="0..1, estimate / log-paired 95% interval",
                  controls=[91,137], native={k:interval(v) for k,v in ref.items()})

    def add(name, zz, values, ok, match=True):
        if not match:
            values = {k:v for k,v in values.items() if k not in ("request_match","pass_match","chosen_slow")}
        x = dict(level={k:interval(v) for k,v in values.items()},
                 vs_native={k:interval(v-ref[k]) for k,v in values.items()},
                 lost_F=interval((old_ok & ~ok).mean(1)), gained_F=interval((~old_ok & ok).mean(1)))
        if match:
            z2 = np.broadcast_to(zz[:,None], (n,2)) if zz.ndim==1 else zz
            x["switch"]=interval((z2!=z[:,None]).mean(1))
        result[name]=x
    if donor is not None:
        alt = choice(donor)
        add("observed_donor",alt,*pick(s,f,y,alt))
    if baseline is not None:
        sb,fb,yb = unpack(baseline,81)
        np.testing.assert_array_equal(fb, np.broadcast_to(fb[:,:,:1],fb.shape))
        np.testing.assert_allclose(sb,np.broadcast_to(sb[:,:,:1],sb.shape),atol=1e-5,rtol=0)
        add("unconditional_B",z,*pick(sb,fb,yb,z),match=False)
    # The next three policies are diagnostics only. All use outcome information.
    pool = data["score"][use,81:,0].reshape(n,8,8)
    eligible = data["F"][use,81:].reshape(n,8,8)
    for metric, values, assess in [
        ("PDMS",pool,s[...,0]), ("R",pool*eligible,s[...,0]*f)
    ]:
        avg = values.mean(1)
        # Prefer native if tied for maximum, otherwise numpy argmax.
        best = np.where(avg[np.arange(n),z]==avg.max(1),z,avg.argmax(1))
        add("rotation8_to_controls_"+metric,best,*pick(s,f,y,best))
        fixed = assess.mean(1).argmax(1)
        add("same_data_best_mean_"+metric,fixed,*pick(s,f,y,fixed))
        oracle = assess.argmax(-1)
        add("same_data_best_each_"+metric,oracle,*pick(s,f,y,oracle))
        values0 = [result[name][metric][0] if name=="native" else result[name]["level"][metric][0]
                   for name in ("native","rotation8_to_controls_"+metric,
                                "same_data_best_mean_"+metric,"same_data_best_each_"+metric)]
        require(max(values0[:2])<=values0[2]+1e-9 and values0[2]<=values0[3]+1e-9,
                "ordering failed")
    return result


def self_test():
    n = 5
    s = np.ones((n,145,7))
    def set_quality(s, p):
        s[...,3] = p
        s[...,0] = (7+5*p)/12
    set_quality(s, .3)
    m = s[:,:16].reshape(n,2,8,7)
    set_quality(m[:,:,1],.9)
    set_quality(m[:,0,2],1.)
    set_quality(m[:,1,3],1.)
    pool = s[:,81:].reshape(n,8,8,7)
    set_quality(pool[:,:,1],.99)
    d = dict(row=np.arange(n),fold=np.full(n,2),turn=np.zeros(n),score=s,
             F=np.ones(s.shape[:2],bool),y=np.zeros(s.shape[:2],int),pi=np.eye(8)[np.zeros(n,int)])
    donor = dict(d,pi=np.eye(8)[np.ones(n,int)])
    group = np.array([0,1,1,1,2])
    test = lambda:report(d,group,0,donor=donor,draws=32)
    r = test()
    assert np.isclose(r["observed_donor"]["vs_native"]["PDMS"][0],.25)
    assert np.isclose(r["rotation8_to_controls_R"]["level"]["progress"][0],.9)
    assert np.isclose(r["same_data_best_each_R"]["level"]["progress"][0],1.)
    # Deliberately mislead the rotation-based teacher. It must lose on fresh controls.
    set_quality(pool[:,:,1],.2)
    set_quality(pool[:,:,4],1.)
    set_quality(m[:,:,4],0.)
    assert test()["rotation8_to_controls_R"]["vs_native"]["PDMS"][0]<0
    donor["row"]=np.arange(n)[::-1]
    try:
        test()
    except AssertionError:
        print("PASS: crossed routing, separate-key evaluation, perfect-information bounds and row mismatch")
        return
    raise AssertionError("accepted mismatched rows")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    for key in ("model","donor","baseline","design","out"):
        ap.add_argument("--"+key,type=Path)
    a=ap.parse_args()
    if a.self_test and __debug__:
        self_test()
    elif a.model and a.design and a.out:
        d=read(a.model)
        g=np.load(a.design/"group.npy",allow_pickle=False)
        split=np.load(a.design/"split.npy",allow_pickle=False)
        require(np.all((d["row"]>=0)&(d["row"]<len(split))) and (split[d["row"]]==1).all(),
                "expected held-out rows only")
        require(not set(g[split==1]) & set(g[split==0]),"split log overlap")
        donor=read(a.donor) if a.donor else None
        base=read(a.baseline) if a.baseline else None
        results={name:report(d,g,k,donor,base) for k,name in enumerate(["natural","turn"])}
        for name,n in (("natural",256),("turn",64)):
            require(results[name]["frames"]==n,"unexpected cohort size")
        with a.out.open("x") as fh:
            json.dump(results,fh,allow_nan=False,indent=2)
    else:
        ap.error("--self-test without -O, or --model --design --out [--donor] [--baseline]")
