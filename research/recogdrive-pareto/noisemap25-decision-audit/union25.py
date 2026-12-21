"""CPU audit of the exact hindsight ceiling for switching among archived top-1 decisions."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np

P = Path(__file__).resolve().parent.parent
PARENT = "Dense4096"
ARMS = ("flat", "pair", "intent")
SEEDS = (19, 37, 71)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def slots(a, shape):
    check(a.shape == shape and a.dtype.kind in "iu" and ((a >= 0) & (a < 16)).all(), "slot ids")


def summarize(s, picks):
    """[frame, key, 16] PDMS; picks[...,0] is the parent. No pooling across keys."""
    check(s.ndim == picks.ndim == 3 and s.shape[1:] == (2, 16) and picks.shape[2] >= 2
          and np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1.00001, "score layout")
    slots(picks, (*s.shape[:2], picks.shape[-1]))
    values = np.take_along_axis(s, picks, axis=2)
    high = values >= .90
    rescue = (s >= .90).any(2) & (values[..., 0] < .60)
    values = values.astype(float)
    parent, union, best = values[..., 0], values.max(2), s.max(2).astype(float)
    gain, missed = union-parent, best-union
    gap = best-parent
    n = 1 + np.count_nonzero(np.diff(np.sort(picks, axis=2), axis=2), axis=2)
    upper = np.maximum(0, values-parent[..., None]).sum(2)
    np.testing.assert_allclose(gain+missed, gap, atol=1e-12, rtol=0)
    large = gap >= .30
    out = dict(parent_S=parent, union_S=union, oracle16_S=best, parent_regret=gap,
               recovered=gain, uncovered=missed, sum_individual_gains=upper, overlap=upper-gain,
               distinct_slots=n, unanimous_loss=gap*(n == 1), improved=gain > 0,
               oracle_hit=missed == 0, lost90=(s >= .90).any(2) & ~high.any(2),
               large_recovered=gain*large, large_uncovered=missed*large,
               only_rescue_ceiling=np.where(rescue,best,parent),
               except_rescue_ceiling=np.where(rescue,parent,best),
               rescue_possible=rescue, rescue_to90=rescue & high.any(2),
               rescue_recovered=gain*rescue, rescue_uncovered=missed*rescue)
    out.update({f"distinct_{j}_rate": n == j for j in range(1, picks.shape[-1]+1)})
    return out


def changes(s, parent, child):
    """Keep the exception set fixed even when another model changes the winner."""
    i,j = np.indices(s.shape[:2])
    a,b = s[i,j,parent],s[i,j,child]
    high = (s>=.9).any(2)
    severe = high & (a<.60)
    mid = high & ~severe & (a<.90)
    ds = b.astype(float)-a
    return dict(delta=ds, severe=ds*severe, mid=ds*mid, rest=ds*~(mid|severe),
                rescued90=severe & (b>=.9), new_collapse=high & (a>=.60) & (b<.60),
                bad_switch_from90=(a>=.90) & (b<.60))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_live(path, expected, tag, digest, rows, y):
    raw = path.read_bytes()
    check(sha(raw) == expected, "live SHA256 mismatch: "+tag)
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        for k, v in dict(arm=tag, digest=digest, k=16, keys=[91, 137], row=rows).items():
            np.testing.assert_array_equal(f[k], v, err_msg=tag+" "+k)
        pick = f["chosen"]
        slots(pick, y.shape[:2])
        i, j = np.indices(pick.shape)
        np.testing.assert_array_equal(f["z"], pick//2)
        np.testing.assert_array_equal(f["y"], y[i, j, pick])
        return pick


def read(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    dest = parser.parse_args().output
    check(not dest.exists(), "output must be fresh")
    old, root, p1 = (Path(os.environ[k]) for k in ("OLD", "R24", "P1"))
    sys.path.insert(0, str(P/"noisemap21-direct-value"))
    from assess import base, cache
    pub23, pub24 = P/"noisemap23-scorer-results", P/"noisemap24-intent-results"
    a, b = (read(d/"runs.json") for d in (pub23, pub24))
    design = read(P/"noisemap21-direct-results/inputs.json")["sha256"]
    for name in ("group.npy", "split.npy"):
        check(sha((p1/"design"/name).read_bytes()) == design["design/design/"+name], name)
    g, split = base.design(p1)
    with np.load(old/"recovery/rebuilt/labels.npz", allow_pickle=False) as f:
        rows, y = f["row"], f["y"]
        check(f["pool"].item() == a["pool_sha256"] == b["pool_sha256"], "pool reference")
    check(y.shape == (256, 2, 16, 9) and sha(y.tobytes()) == a["labels_sha256"] == b["labels_sha256"],
          "frozen labels")
    base.validate(y)
    check(rows.shape == (256,) and rows.dtype.kind in "iu" and len(set(rows)) == 256
          and rows.min() >= 0 and rows.max() < len(g) and (split[rows] == 1).all()
          and len(set(g[rows])) == 13, "held cohort")
    ci = cache.ci_fn(g[rows])
    parent_sha = a["fits"][PARENT]["weights"]["pool"]
    verified = {}
    s = y[..., 0]
    i, j = np.indices(s.shape[:2])

    def load(tag):
        if tag == PARENT:
            folder, pub, digest, live = old, pub23, parent_sha, a["fits"][tag]["live"]["16"]
        else:
            rec = b["fits"][tag]
            check(rec["parent"] == PARENT and rec["teacher"] == parent_sha, tag+" teacher")
            folder, pub, digest, live = root, pub24, rec["weights"]["best"], rec["live"]
        verified[tag] = live["scores_sha256"]
        pick = read_live(folder/tag/"live16/scores.npz", verified[tag], tag, digest, rows, y)
        target = read(pub/tag/"actual-16.json")["levels"][tag]["S"]
        np.testing.assert_allclose(ci({"S": s[i, j, pick]})["S"], target, atol=2e-5, rtol=0)
        return pick

    def report(metrics):
        d = ci(metrics)
        d["distinct_slots"] = [x/100 for x in d["distinct_slots"]]
        return d

    parent = load(PARENT)
    all_picks = [parent]
    by_seed = {}
    transitions = {arm:[] for arm in ARMS}
    reference = read(pub24/"seeds.json")["by_seed"]
    for seed in SEEDS:
        prefix = "D" if seed == 19 else "D"+str(seed)
        kids = [load(prefix+"_"+arm) for arm in ARMS]
        all_picks.extend(kids)
        for arm,kid in zip(ARMS,kids):
            transitions[arm].append(changes(s,parent,kid))
        d = summarize(s, np.stack([parent, *kids], axis=2))
        gains = [reference[str(seed)][arm+"_minus_Dense4096"]["gained"][0] for arm in ARMS]
        np.testing.assert_allclose(ci({"v": d["sum_individual_gains"]})["v"][0], sum(gains),
                                   atol=2e-5, rtol=0)
        by_seed[str(seed)] = d
    avg = {k: np.mean([d[k] for d in by_seed.values()], axis=0) for k in d}
    joint = summarize(s, np.stack(all_picks, axis=2))
    joint["extra_vs_seed_mean"] = joint["union_S"]-avg["union_S"]
    fixed = {k:ci({name:np.mean([r[name] for r in seeds],axis=0)
                    for name in seeds[0]}) for k,seeds in transitions.items()}
    for u in fixed.values():
        np.testing.assert_allclose(u["delta"][0],sum(u[k][0] for k in ("severe","mid","rest")),atol=1e-8)
    doc = dict(fixed_parent_groups=fixed, frames=256, keys=[91, 137], logs=13, live_sha256=verified,
               pool_reference=a["pool_sha256"], labels_sha256=a["labels_sha256"],
               per_seed={k: report(v) for k, v in by_seed.items()}, mean_seed=report(avg),
               all9_plus_parent=report(joint),
               scope="Hindsight true S on delivered slots only. Not a score-ensemble bound. "
                     "Per seed: Dense4096 plus flat, pair, intent. Mean seeds before inference. "
                     "Average keys per frame, frames per log, then 13 logs equally. [mean, low, high] "
                     "paired 95% log bootstrap x100 except distinct_slots (count). All contributions "
                     "and rates use all rows. Recovered + uncovered = oracle16 - parent. Overlap "
                     "is sum of individual positive gains minus recovered. Large: regret >=30. "
                     "Rescue: parent <60 and oracle16 >=90. Distinct means slot IDs, not behaviors.")
    text = json.dumps(doc, allow_nan=False, indent=1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        f.write(text+"\n")
    print({k: doc[k]["union_S"] for k in ("mean_seed", "all9_plus_parent")})


if __name__ == "__main__":
    main()
