"""R38 read-only R36/37 panel replay. fast never launches a simulator.
All public sums are additive by anonymous (part,group). Array axes are named
in the payload. Scores and gaps are in [0,1] and [-1,1]. Missing strata
have zero observations. No deployment or policy gradient estimate here.
"""
import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np

from recover37 import path, ARMS
from export37 import metrics, ordered_add
from credit37 import coefficient, MODES, allocation

ROOTS = np.array([[0, 1, 2], [5, 6, 7]])
SPARE = np.array([[3, 4], [8, 9]])
CHOICES = ("I", "H", "P", "P2", "I2")
PAIRS = (("I","I2"), ("I","H"), ("H","I2"), ("I","P"), ("H","P"),
         ("I","P2"), ("H","P2"))
GATES = [1,2,4,5,6]
DETAIL = ("severity","peak","sign")


def root():
    return Path(os.environ["OUT38"])


def band(v):
    return ("zero" if v == 0. else "under70" if v < .7 else
            "70to90" if v < .9 else "90plus")


def good(s):
    return (s[...,0] >= .9-1e-7) & (s[...,GATES] >= 1.-1e-7).all(-1)


def mapping(f):
    if not len(f["picks"]):
        return {}
    return {(int(k), ARMS[int(a)]):j for j,(k,a) in enumerate(zip(f["slot"], f["arm"]))}


def pool_sums(sums, f, pilot, lookup):
    # Initial 12 contain slots 0/5 among the broad eight, counted exactly once.
    initial = np.concatenate([pilot, f["parent"][[1,2,6,7]]])
    fresh = f["parent"][SPARE].reshape(4,9)
    reference = np.vstack((initial, fresh))
    raw_best, ref_best = initial[:,0].max(), reference[:,0].max()
    qual = good(initial)
    bucket = "has90" if qual.any() else "no90"
    jbase = {int(k):i for i,k in enumerate(f["picks"])}
    fired = np.isin(ROOTS, f["picks"])
    kinds = np.array([f["kind"][jbase[k]] if k in jbase else "" for k in ROOTS.flat]).reshape(2,3)
    core = np.isin(kinds, ["NC","DAC","TTC","comfort"])
    for mode in ("fresh","I","H","IP","safetyI_comfortH","safetyH_comfortI","coreI","coreH"):
        hit = fired if mode in ("I","H","IP") else core
        act = allocation(hit, int(f["row"])) if mode != "fresh" else np.zeros((2,3), bool)
        tail, gain, strict, transitions = fresh.copy(), 0., 0, 20
        for r in range(2):
            for pos, col in enumerate(np.flatnonzero(act[r])):
                k = ROOTS[r,col]
                kind = str(kinds[r,col])
                # IP: I except for available progress P; all unused slots refill independently.
                arm = {"safetyI_comfortH":"H" if kind=="comfort" else "I",
                       "safetyH_comfortI":"I" if kind=="comfort" else "H",
                       "IP":"P" if kind=="progress" and (k,"P") in lookup else "I",
                       "coreI":"I","coreH":"H"}.get(mode,mode)
                out = f["result"][lookup[k,arm]]
                tail[2*r+pos] = out
                stat = metrics(f["scores"][jbase[k]], out, kind, f["z"][k])
                strict += int(stat["strict"])
                gain += stat["gain"]
                # Native tail transitions generated, excluding any replay or VJP cost.
                transitions -= {"I":0,"H":3,"P":4}[arm]
        pool = np.vstack((initial, tail))
        best = pool[:,0].max()
        ordered_add(sums, f"pool/{bucket}/{mode}", dict(
            scenes=1, activated=act.sum(), refill=4-act.sum(), eligible=fired.sum(), core=core.sum(),
            transitions=transitions, strict=strict, gain=gain, mean16=pool[:,0].mean(),
            mean_fresh16=reference[:,0].mean(), best12=raw_best, best16=best, best_fresh16=ref_best,
            best_increment=best-raw_best, beat12=best>raw_best+1e-7, beat_fresh=best>ref_best+1e-7,
            lost_to_fresh=best<ref_best-1e-7, good12=qual.sum(), good16=good(pool).sum(),
            found90=good(tail).any(), has90=good(pool).any(), has90_fresh=good(reference).any(),
            found97=(good(tail) & (tail[:,0]>=.97)).any(),
            good_exec_classes=len(np.unique(pool[good(pool),8]))))


def pairs(sums, f, lookup):
    for i,k in enumerate(f["picks"]):
        rank = 1+k//5
        tag = str(f["kind"][i])
        before = f["scores"][i]
        # Preassigned independent alternative with the same request, never the parent.
        # Some alternatives recur for other parents. Cluster by log, not retry.
        spare = SPARE[rank-1, int(k%5 == 3)]
        y = {"I2":f["parent"][spare]}
        for a in CHOICES[:-1]:
            if (k,a) in lookup:
                y[a] = f["result"][lookup[k,a]]
        m = {a:metrics(before, v, tag, f["z"][k]) for a,v in y.items()}
        fields = {x:np.array([m[a][x] if a in m else 0. for a in CHOICES])
                  for x in ("attempt","delta","gain","loss","strict","fixed","down10","reason_clear",
                            "pass_all","same_execution","child_match","up10","after90")}
        fields.update(n=1, parent=before[0], before_bad=before[GATES]<1.,
                      live=f["usable"][i], only_progress=tag=="progress")
        # Exposure and joint successes on exactly the common parents for each pair.
        keys = ("joint_n","left_only","right_only","both","either","best_gain","beats_both_I")
        cross = np.zeros((len(keys),len(PAIRS)))
        for j,(a,b) in enumerate(PAIRS):
            if a in m and b in m:
                l,r = bool(m[a]["strict"]),bool(m[b]["strict"])
                u = max(m[a]["gain"], m[b]["gain"])
                cross[:,j] = (1,l and not r,r and not l,l and r,l or r,u,
                              u>max(m["I"]["gain"],m["I2"]["gain"])+1e-7)
        fields.update(zip(keys,cross))
        # Compare paired scalar credit. Absent arms contribute no exposure / mass.
        weights = np.stack([coefficient(0., fields["delta"], a) if a!="shortfall"
                            else coefficient(before[0], before[0]+fields["delta"], a)
                            for a in MODES])
        fields.update(wabs=abs(weights), wsq=weights**2, wpos=np.maximum(weights,0.),
                      small_sq=weights**2*(abs(fields["delta"])<.03-1e-7))
        ordered_add(sums, f"rank{rank}/{band(before[0])}/{tag}/live{int(f['usable'][i])}", fields)


def fast(sums, f, archive):
    lookup = mapping(f)
    pairs(sums, f, lookup)
    pool_sums(sums, f, archive["pilot_scores"], lookup)
    # Old timings include overlap. Never assign shared GPU times to individual arms.
    ordered_add(sums, "cached", dict(scenes=1, parent=len(f["parent"]), triggered=len(f["picks"]),
                scored_retry=len(lookup), r36_tail_seconds=archive["tail_seconds"],
                r36_latency_seconds=archive["wall_latency_s"],
                retries=np.bincount(np.asarray(f.get("arm",[]),int), minlength=len(ARMS))))


def comfort_row(model, row, f):
    """One simulator pass on all triggered parent plans plus matched I/H.
    Save even zero-size batches. These files may also be used by frozen jobs.
    """
    from engine34 import save_array
    from comfort38 import score_comfort
    p = root()/"private/comfort"/model/f"{row}.npz"
    if p.exists():
        with np.load(p,allow_pickle=False) as a:
            return dict(a)
    picks = f["picks"]
    n = len(picks)
    if n:
        lookup = mapping(f)
        ids = np.array([[lookup[k,a] for a in ("I","H")] for k in picks])
        plans = np.vstack((f["plan"][picks], f["child"][ids.ravel()]))
        started = time.monotonic()
        scores, _, s = score_comfort(row, plans)
        elapsed = time.monotonic()-started
        data = {key:s[key][:n] for key in DETAIL}
        data.update({"child_"+key:s[key][n:].reshape(n,2,6) for key in DETAIL})
        data.update(score=scores[:n], child_score=scores[n:].reshape(n,2,9), seconds=elapsed)
    else:
        data = {k:np.empty((0,6)) for k in DETAIL}
        data.update({"child_"+k:np.empty((0,2,6)) for k in DETAIL})
        data.update(score=np.empty((0,9)),child_score=np.empty((0,2,9)),seconds=0.)
    save_array(p, **data)
    return data


def comfort_sums(sums, f, data):
    ordered_add(sums,"cost",dict(scenes=1, scored=3*len(f["picks"]), calls=int(bool(len(f["picks"]))),
                                 replay_seconds=data.get("seconds",0.)))
    lookup = mapping(f)
    for i,k in enumerate(f["picks"]):
        reason = str(f["kind"][i])
        before = f["scores"][i]
        sev = data["severity"][i]
        peak, sign = data["peak"][i], data["sign"][i]
        fail = sev>=1.
        top = int(sev.argmax())
        y = data["child_severity"][i]
        bad = y>=1.
        children = f["result"][[lookup[k,a] for a in ("I","H")]]
        old = np.vstack((before,children))
        replay = np.vstack((data["score"][i],data["child_score"][i]))
        recalc = np.r_[fail.any(),bad.any(1)]
        strict = np.array([metrics(before,c,reason,f["z"][k])["strict"] for c in children])
        info = dict(n=1, failures=fail, coexist=np.outer(fail,fail),
                    n_fail=np.eye(7)[fail.sum()], severity=sev, excess=np.maximum(0.,sev-1.),
                    peak_failed=peak*fail, early=fail & (peak<1.), positive=(sign>0)*fail,
                    time_hist=np.eye(5)[np.clip(np.floor(peak).astype(int),0,4)]*fail[:,None],
                    score_shift=np.abs(old[:,0]-replay[:,0]),
                    bit_shift=old[:,5]!=replay[:,5], bit_disagree=(replay[:,5]<1.)!=recalc,
                    after_fail=bad, cleared=fail & ~bad, added=~fail & bad, strict=strict,
                    top_cleared=fail[top] & ~bad[:,top], new_fail=(~fail & bad).any(1),
                    strict_no_new=strict & ~(~fail & bad).any(1), comfort_after=children[:,5],
                    severity_delta=y-sev, peak_max_delta=y.max(1)-sev.max())
        which = f"s{top}" if fail.any() else "ok"
        ordered_add(sums, f"rank{1+k//5}/{band(before[0])}/{reason}/{which}", info)


def payload(stage,model,part,shard):
    import panel36
    rows, logs = panel36.task_rows(panel36.read(),part,shard)
    groups = {}
    axes = dict(arms=CHOICES,pairs=PAIRS,modes=MODES,weight_axes=["modes","arms"],
                archived_arms=ARMS,gates=["NC","DAC","TTC","comfort","direction"])
    if stage=="comfort":
        import sim32
        from comfort38 import SYMPTOMS
        sim32.init_cpu()
        axes = dict(arms=["I","H"],symptoms=SYMPTOMS,child_axes=["arms","symptoms"],
                    replay_order=["parent","I","H"],time_bins=["0-1","1-2","2-3","3-4","4"])
    for row,log in zip(rows,logs):
        if (root()/"YIELD").exists():
            sys.exit(75)
        row = int(row)
        sums = groups.setdefault(int(log),{})
        with np.load(path(model,row), allow_pickle=False) as z:
            f = {k:z[k] for k in ("row","parent","picks","kind","scores","slot","arm","result",
                                 "usable","z","child","plan") if k in z.files}
        if stage=="fast":
            with np.load(panel36.private_row(model,row),allow_pickle=False) as archive:
                fast(sums, f, archive)
        else:
            comfort_sums(sums,f,comfort_row(model,row,f))
    def encode(g):
        return {k:{name:v.tolist() for name,v in t.items()} for k,t in g.items()}
    return dict(schema="r38-cache-v1",stage=stage,model=model,part=part,shard=shard,
                rows=len(rows),axes=axes,by_log=[dict(group=i,sums=encode(g)) for i,g in sorted(groups.items())])


def main():
    from engine34 import put
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("fast","comfort"))
    p.add_argument("model",choices=("D0","A10","A20"))
    p.add_argument("part",choices=("cal","rep"))
    p.add_argument("shard",type=int,choices=(0,1))
    a=p.parse_args()
    dest=root()/"public/cache"/f"{a.stage}.{a.model}.{a.part}.{a.shard}.json.gz"
    put(dest,payload(**vars(a)))


if __name__=="__main__":
    main()
