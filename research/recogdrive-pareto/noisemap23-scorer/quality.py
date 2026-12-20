"""Paired D0 supervision schedules only. No GPU, model, simulator or evaluation data needed."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def check(ok, name):
    if not ok:
        raise ValueError(name)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def file_sha(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1<<20), b""):
            sha.update(block)
    return sha.hexdigest()


def paired(select, rows, offsets, labels, scores, groups, seed=19, stratum="slow", fraction=.5):
    """Uniform redraw vs targeted replacement, both excluding the original row.

    Only training candidates are eligible. The changed ID mask matches exactly.
    All class, epoch and scene identities remain those of the original schedule.
    """
    check(stratum in ("slow", "fail") and 0 < fraction <= 1, "trial settings")
    check(select.ndim == 2 and select.shape[1] == len(rows) and select.dtype.kind in "iu", "schedule")
    check(len(rows) and len(np.unique(rows)) == len(rows) and min(rows) >= 0 and
          max(rows) < len(groups) and select.size > 0, "train rows")
    check(len(offsets) == len(groups)+1 and offsets[0] == 0 and offsets[-1] == len(labels)
          and (offsets[1:] > offsets[:-1]).all(), "ownership")
    check(labels.dtype.kind in "iu" and np.isin(labels, np.arange(8)).all()
          and scores.shape == (len(labels),7), "label or score layout")
    owner = np.repeat(np.arange(len(groups),dtype=np.int32), np.diff(offsets).astype(int))
    train = np.zeros(len(groups),bool)
    train[rows] = True
    ids = np.flatnonzero(train[owner])
    s = scores[ids]
    check(np.isfinite(s).all() and s.min() >= -1e-6 and s.max() <= 1+1e-6, "invalid V1")
    np.testing.assert_allclose(s[:,0],s[:,1]*s[:,2]*(5*s[:,3]+5*s[:,4]+2*s[:,5])/12,
                               rtol=0,atol=2e-6)
    passed = np.zeros(len(labels),bool)
    passed[ids] = (s[:,[1,2,4,5,6]] >= .999999).all(1)
    low = np.zeros(len(labels),bool)
    low[ids] = s[:,0] < .8
    key = 8*owner+labels.astype(np.int32)
    # Order the targeted subset first so both arms can share a quantile.
    pool = ids[passed[ids]] if stratum == "slow" else ids
    target = passed[pool] & ((scores[pool,0] >= .9) if stratum=="slow" else True)
    n = np.bincount(key[pool], minlength=8*len(groups))
    m = np.bincount(key[pool[target]], minlength=len(n))
    start = n.cumsum()-n
    pool = pool[np.lexsort((~target,key[pool]))]
    pos = np.full(len(labels),-1,np.int32)
    pos[pool] = np.arange(len(pool))-start[key[pool]]
    random, quality = select.copy(), select.copy()
    rng = np.random.default_rng([seed, 22391])
    summary = dict(stratum=stratum, fraction=fraction, seed=seed, slots=int(select.size),
                   low_moving=0, no_target=0, no_contrast=0, eligible=0, changed=0,
                   distinct_treatments=0, protect_failed=0, protect_s80=0, protect_stop=0)
    hist = np.zeros(8,int)
    seen = np.zeros(len(rows),bool)
    dose = np.zeros((3,4),float)
    changed = np.zeros_like(dose)
    for epoch, src in enumerate(select):
        check(((offsets[rows]<=src)&(src<offsets[rows+1])).all(), "source ownership")
        z = labels[src]
        k = key[src]
        valid = low[src] & (z!=0) & (passed[src] == (stratum=="slow"))
        # Need a non-target alternative besides the original, else no identifiable contrast.
        ok = valid & (m[k]>0) & (n[k]-m[k]>=2)
        summary["low_moving"] += int(valid.sum())
        summary["no_target"] += int((valid & (m[k]==0)).sum())
        summary["no_contrast"] += int((valid & (m[k]>0) & (n[k]-m[k]<2)).sum())
        summary["eligible"] += int(ok.sum())
        mask = ok & (rng.random(len(rows))<fraction)
        j = k[mask]
        u = rng.random(len(j))
        origin = pos[src[mask]]
        check(((origin>=m[j]) & (origin<n[j])).all(), "random exclusion")
        rank = (u*(n[j]-1)).astype(int)
        random[epoch,mask] = pool[start[j]+rank+(rank>=origin)]
        quality[epoch,mask] = pool[start[j]+(u*m[j]).astype(int)]
        check(passed[quality[epoch,mask]].all(), "failed replacement")
        if stratum=="slow":
            check((scores[quality[epoch,mask],0]>=.9).all() and passed[random[epoch,mask]].all(),
                  "invalid slow intervention")
        for i,arm in enumerate((src,random[epoch],quality[epoch])):
            if i:
                check(np.array_equal(key[arm],k) and np.array_equal(src!=arm,mask),"slot drift")
            metrics = np.stack((scores[arm,0],scores[arm,3],passed[arm],
                                passed[arm] & (scores[arm,0]>=.9)),axis=1)
            dose[i] += metrics.sum(0,dtype=float)
            changed[i] += metrics[mask].sum(0,dtype=float)
        seen |= mask
        hist += np.bincount(z[mask].astype(int),minlength=8)
        summary["changed"] += int(mask.sum())
        summary["distinct_treatments"] += int((random[epoch]!=quality[epoch]).sum())
        summary["protect_failed"] += int((~mask & ~passed[src]).sum())
        summary["protect_s80"] += int((~low[src]).sum())
        summary["protect_stop"] += int((z==0).sum())
    def stats(arr):
        return dict(zip(("S","progress","F","F90"),arr.tolist()))
    def panel(a,n):
        if n==0:
            return None
        values = 100*a/n
        return dict(base=stats(values[0]), random=stats(values[1]), quality=stats(values[2]),
                    quality_minus_random=stats(values[2]-values[1]))
    summary.update(affected_frames=int(seen.sum()),affected_logs=len(np.unique(groups[rows[seen]])),
                   changes_by_request=hist.tolist(), overall=panel(dose,select.size),
                   on_edited=panel(changed,summary["changed"]),
                   hashes={a:digest(t) for a,t in zip(("base","random","quality"),(select,random,quality))})
    return random,quality,summary


def make(p1,nav8,high,out,seed,stratum,fraction):
    des = p1/"design"
    def read(folder,name):
        return np.load(folder/(name+".npy"),mmap_mode="r",allow_pickle=False)
    split,g,label = [read(des,k) for k in ("split","group","label")]
    sel = read(des,f"select{seed}")
    rows = np.flatnonzero(split==0)
    check(np.bincount(split).tolist()==[85109,18179] and sel.shape==(200,len(rows))
          and not set(g[rows]) & set(g[split==1]),"official split")
    meta = json.loads((des/"exposure.json").read_bytes())
    check(digest(sel)==meta["seeds"][str(seed)]["indices"],"original schedule hash")
    np.testing.assert_array_equal(read(nav8,"tokens"),read(high,"tokens"))
    with np.load(p1/"tracked.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(f["execution"],label)
    info = json.loads((high.parent/"merged.json").read_bytes())
    check(info["test_overlap"]==0 and info["n_candidate"]==len(label)==6361295,"bank lineage")
    off = read(nav8,"offset")
    scores = read(high.parent,"v1")
    baseline = Path(__file__).resolve().parent.parent/"noisemap20-stage2/attribution/g19/table.json"
    expected = json.loads(baseline.read_bytes())["sources"]
    observed = dict(tracked=digest(label),score=file_sha(high.parent/"v1.npy"),
                    offset=file_sha(nav8/"offset.npy"),split=digest(split),log_groups=digest(g),
                    tokens=digest(read(nav8,"tokens")),plans=file_sha(nav8/"plan.npy"))
    check(observed==expected,"mismatch with original G19 bank")
    rand,qual,report = paired(sel,rows,off,label,scores,g,seed,stratum,fraction)
    out.mkdir(parents=True,exist_ok=False)
    report["code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # Private minimal D0 views. Original P1 and label store remain untouched.
    if report["distinct_treatments"]:
        for arm,table in [("random",rand),("quality",qual)]:
            folder = out/arm/"design"
            folder.mkdir(parents=True)
            for name in ("gt","gt_label","split","group","support","label",f"drop{seed}",f"negative{seed}"):
                shutil.copyfile(des/(name+".npy"),folder/(name+".npy"))
            np.save(folder/f"select{seed}.npy",table,allow_pickle=False)
            view = dict(seeds={str(seed):dict(indices=digest(table))},only="D0",
                        trial=stratum,arm=arm,original=digest(sel))
            (folder/"exposure.json").write_text(json.dumps(view,indent=2)+"\n")
    (out/"dose.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print(json.dumps(report["overall"]),report["distinct_treatments"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("p1","nav8","high","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--stratum",choices=("slow","fail"),default="slow")
    p.add_argument("--fraction",type=float,default=.5)
    p.add_argument("--seed",type=int,choices=(19,37,71),default=19)
    make(**vars(p.parse_args()))
