"""Read immutable NavTrain proposals and raw V1 targets for a geometry-only scorer.

Bank rows do not identify a requested maneuver. Only use them in the trajectory
branch. Selection below never consults the scores, source or tracked motion.
"""
import argparse
import hashlib
import json
import operator
from pathlib import Path

import numpy as np

PARETO = Path(__file__).resolve().parent.parent
RECEIPT = PARETO / "noisemap20-stage2/attribution/g19/table.json"
FIT = PARETO / "noisemap20-value-results/data/fitting.json"
N_SCENES, N_PLANS, BASE_N = 103288, 6361295, 8192


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def load(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(2**20), b""):
            h.update(piece)
    return h.hexdigest()


def training_rows(p1):
    """Sorted original fit, all eligible train (incl. fit), original inner-validation IDs."""
    design = Path(p1) / "design"
    g, split = (load(design / (k + ".npy")) for k in ("group", "split"))
    proof = json.loads(RECEIPT.read_bytes())
    fit = json.loads(FIT.read_bytes())["full"]
    check(g.shape == split.shape == (N_SCENES,) and np.isin(split, [0, 1]).all(), "fold shapes")
    for k, x in (("log_groups", g), ("split", split)):
        check(digest(x) == proof["sources"][k], "unexpected " + k)
    train = np.flatnonzero(split == 0)
    check(len(train) == proof["rows"] and not set(g[train]) & set(g[split == 1]), "outer split")
    orig = np.sort(np.random.default_rng(416019).choice(train, BASE_N, replace=False))
    logs = np.unique(g[orig])
    held = np.random.default_rng(416020).permutation(logs)[:round(len(logs)*.2)]
    valid = np.isin(g[orig], held)
    inner, fitted = orig[valid], orig[~valid]
    for key, ids in (("training_hash", fitted), ("validation_hash", inner)):
        check(digest(ids) == fit[key], "prior split hash mismatch " + key)
    expanded = train[~np.isin(g[train], held)]
    return fitted, expanded, inner


def validate_score(y):
    check(y.shape[-1] == 7 and np.isfinite(y).all() and y.min() >= 0 and y.max() <= 1.000001,
          "bad bank labels")
    s,n,c,p,t,h,_ = np.moveaxis(y,-1,0)
    np.testing.assert_allclose(s,n*c*(5*p+5*t+2*h)/12,atol=2e-6,rtol=0)


class Bank:
    def __init__(self, nav8, p1, high, allowed_rows):
        # Receipt checks include the full unfiltered plan and score files.
        # The subset gate below controls access to individual examples.
        self.nav, self.high = Path(nav8), Path(high)
        _, eligible, _ = training_rows(p1)
        ids = np.asarray(allowed_rows)
        check(ids.ndim == 1 and ids.dtype.kind in "iu" and len(ids)>0 and
              len(np.unique(ids))==len(ids) and np.isin(ids,eligible).all(), "bank rows outside fit logs or duplicate")
        self.ids = ids.astype(np.int64,copy=True)
        self.allowed = np.zeros(N_SCENES,dtype=bool)
        self.allowed[self.ids] = True
        self.allowed.flags.writeable = self.ids.flags.writeable = False
        sources = json.loads(RECEIPT.read_bytes())["sources"]
        nav, high = self.nav, self.high
        paths = {"offset":nav/"offset.npy", "plans":nav/"plan.npy", "score":high.parent/"v1.npy"}
        for name, path in paths.items():
            check(file_digest(path)==sources[name], "bank SHA mismatch " + name)
        tokens = load(nav/"tokens.npy")
        check(tokens.shape==(N_SCENES,) and digest(tokens)==sources["tokens"], "token mismatch")
        np.testing.assert_array_equal(tokens,load(high/"tokens.npy"))
        meta = json.loads((high.parent/"merged.json").read_bytes())
        check(meta["test_overlap"] == 0 and meta["n_candidate"] == N_PLANS, "unexpected merge")
        self._open()
        o = self._off
        check(o.dtype.kind in "iu" and o.shape==(N_SCENES+1,) and o[0]==0 and o[-1]==N_PLANS
              and (o[1:]>o[:-1]).all(), "bad offsets")
        check(self._plans.shape==(N_PLANS,8,3) and self._score.shape==(N_PLANS,7), "shape mismatch")

    def _open(self):
        self._off = load(self.nav/"offset.npy")
        self._plans = load(self.nav/"plan.npy")
        self._score = load(self.high.parent/"v1.npy")

    def __getstate__(self):
        # Spawned loader workers should reopen the three mappings, not copy their bytes.
        return {k:v for k,v in vars(self).items() if k not in ("_off","_plans","_score")}

    def __setstate__(self, fields):
        self.__dict__.update(fields)
        self._open()

    def indices(self,row,count,seed):
        row,count,seed = map(operator.index,(row,count,seed))
        check(0<=row<len(self.allowed) and self.allowed[row], "disallowed scene")
        check(count>0 and seed>=0, "invalid count or seed")
        a,b = map(int,self._off[row:row+2])
        rng = np.random.default_rng([seed,row])
        times,remainder = divmod(count,b-a)
        if times==0:
            return a+rng.choice(b-a,count,replace=False)
        # Balanced repeats only for short scenes. Shuffle to avoid a visible fixed prefix.
        idx = np.concatenate([np.tile(np.arange(b-a),times),rng.choice(b-a,remainder,replace=False)])
        rng.shuffle(idx)
        return a+idx

    def sample(self,row,count,seed):
        idx = self.indices(row,count,seed)
        p = self._plans[idx].astype(np.float32,copy=False)
        y = self._score[idx].astype(np.float32,copy=False)
        check(np.isfinite(p).all(),"nonfinite proposals")
        validate_score(y)
        return p,y


def audit(bank, rows, count, epochs, seed):
    """Census and planned exposure. Sample by immutable candidate ID, never by score."""
    rows = np.asarray(rows)
    check(epochs>0 and count>0 and seed>=0 and len(rows)>0 and np.isin(rows,bank.ids).all(), "scope")
    seen = np.zeros(len(bank._plans),dtype=bool)
    below,above,fails,zeros,mixed = (np.zeros(epochs,dtype=np.int64) for _ in range(5))
    for i in rows:
        ix = np.stack([bank.indices(i,count,seed+j) for j in range(epochs)])
        seen[ix] = True
        y = bank._score[ix]
        validate_score(y)
        check(np.isfinite(bank._plans[ix]).all(), "nonfinite proposals")
        s = y[...,0]
        lo,hi = s<.80,s>=.90
        below += lo.sum(1)
        above += hi.sum(1)
        fails += (y[...,[1,2,4,5,6]]<.999999).any(2).sum(1)
        zeros += (s==0).sum(1)
        mixed += lo.any(1) & hi.any(1)
    size = bank._off[rows+1].astype(np.int64)-bank._off[rows]
    n = len(rows)*count
    return dict(rows=len(rows), available_ids=int(size.sum()), drawn=n*epochs, distinct_ids=int(seen.sum()),
                distinct_fraction=float(seen.sum()/size.sum()), short_rows=int((size<count).sum()),
                repeated_slots_within_draw=int((count-np.minimum(size,count)).sum())*epochs,
                fraction_below80=(below/n).tolist(), fraction_at_least90=(above/n).tolist(),
                fraction_fail_five=(fails/n).tolist(), fraction_zero=(zeros/n).tolist(),
                fraction_frames_with_both_tails=(mixed/len(rows)).tolist())


def main():
    a=argparse.ArgumentParser()
    for name in ("nav8","p1","high","out"):
        a.add_argument(name,type=Path)
    a.add_argument("--count",type=int,default=16)
    a.add_argument("--epochs",type=int,default=10)
    a.add_argument("--seed",type=int,default=19)
    args=a.parse_args()
    fitted,expanded,inner=training_rows(args.p1)
    b=Bank(args.nav8,args.p1,args.high,expanded)
    report=dict(scope="train only, one list per scene per epoch, seed+epoch (zero based)",
                count=args.count,epochs=args.epochs,seed=args.seed,held_frames=len(inner))
    for key,rows in (("base",fitted),("expanded",expanded)):
        report[key]=audit(b,rows,args.count,args.epochs,args.seed)
        print(key,report[key]["available_ids"],report[key]["distinct_ids"],flush=True)
    with args.out.open("x") as f:
        json.dump(report,f,indent=1,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
