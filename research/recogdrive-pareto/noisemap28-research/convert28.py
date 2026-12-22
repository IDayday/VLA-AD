"""Read the 52 archived router fits. No update, new rollout, or row export."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "noisemap20-selector"))
from ranker import DATA, at, design, read_shards, require, validate
from replay import ci_fn

REF = ROOT / "noisemap27-intent-results/data/p2"
EDGES = (("P4", "top3"), ("P2", "P1"), ("balanced", "P4"), ("P4", "iid"))
FEEDBACK = tuple(range(0, 32769, 4096))


def measure(pi, initial, y):
    """One row per scene, average all evaluation keys before comparing policies."""
    n = len(initial)
    require(pi.shape == initial.shape == (n, 8) and y.shape == (n, 16, 8, 9), "layout")
    for p in (pi, initial):
        require(np.isfinite(p).all() and (p >= 0).all(), "probabilities")
        np.testing.assert_allclose(p.sum(1), 1., rtol=0, atol=1e-8)
    i = np.arange(n)
    z, start = pi.argmax(1), initial.argmax(1)
    score = y[..., 0]
    s, old = score[i, :, z], score[i, :, start]
    chosen = y[i, :, z]
    q = score.mean(1, dtype=float)
    qr = (score*y[..., 7]).mean(1, dtype=float)
    p3 = pi.copy()
    p3[i[:, None], pi.argsort(1)[:, :5]] = 0
    p3 /= p3.sum(1, keepdims=True)
    j = (pi*q).sum(1)
    g = q[i, z]
    delta = pi-initial
    dj = (delta*q).sum(1)
    dg = g-q[i, start]
    changed = z != start
    return dict(J=j, G=g, G_minus_J=g-j, J3=(p3*q).sum(1), J_R=(pi*qr).sum(1),
                G_R=qr[i, z], J3_R=(p3*qr).sum(1), dJ=dj, dG=dg,
                dJ_unchanged=dj*(~changed), dJ_switched=dj*changed,
                gained=dg.clip(min=0), given_back=(-dg).clip(min=0),
                changed=changed.astype(float), improved=(dg>0).astype(float),
                worsened=(dg<0).astype(float), tv=.5*np.abs(delta).sum(1),
                mass_to_better=(delta*(q>q[i,start,None])).sum(1),
                lost90=((old>=.9)&(s<.9)).mean(1), gain90=((old<.9)&(s>=.9)).mean(1),
                F=chosen[..., 7].mean(1, dtype=float),
                W=(chosen[..., 7]*(chosen[..., 8]==z[:,None])).mean(1, dtype=float))


def trajectory(weights, x, prior, y):
    require(len(weights)==len(FEEDBACK) and np.all(weights[0]==0)
            and np.isfinite(weights).all() and (prior>0).all(), "initialization")
    curve = {}
    for budget, w in zip(FEEDBACK, weights):
        logits = np.log(prior) + x @ w
        p = np.exp(logits-logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        curve[str(budget)] = measure(p, prior, y)
    # Time averages over the full fixed budget, not best-checkpoint values.
    area = {}
    for k in ("G","J","J3","G_R","J_R","J3_R","dG","dJ","dJ_unchanged","dJ_switched"):
        vals = np.stack([f[k] for f in curve.values()])
        area[k] = .5*(vals[:-1]+vals[1:]).mean(0)
    curve["area"] = area
    return curve


def paired(ci, a, b):
    return {u:ci({k:v-b[u][k] for k,v in row.items()}) for u,row in a.items()}


def archive(model, signal, held, logs, split, folder, new):
    run = model+"-"+signal
    ref = json.loads((REF/(run+".json")).read_bytes())
    with np.load(new/"pool"/model/"scored.npz", allow_pickle=False) as f:
        rows, y = f["row"][128:], f["y"][128:,32:]
        require(f["sha"].item()==ref["generator"] and len(rows)==ref["eval_frames"]==256
                and len(np.unique(rows))==256 and (split[rows]==1).all(), "evaluation rows")
        np.testing.assert_array_equal(f["keys"][32:], ref["eval_keys"])
    validate(y)
    ii = at(held["row"],rows)
    p = held["pi"][ii].astype(float)
    x = np.c_[held["x"][ii,1536:], p]
    p = p/p.sum(1,keepdims=True)
    require(len(np.unique(logs[rows]))==ref["eval_logs"]==13, "logs")
    ci = ci_fn(logs[rows])
    raw, levels = {}, {}
    for name, meta in ref["arms"].items():
        path = folder/run/(name+".npz")
        require(hashlib.sha256(path.read_bytes()).hexdigest()==meta["sha"], "weight archive")
        with np.load(path,allow_pickle=False) as d:
            tr = d["row"]
            require(len(tr)==ref["train"] and not set(logs[tr]) & set(logs[rows]), "split")
            features = np.c_[np.clip((x-d["mean"])/d["sd"],-4,4)/np.sqrt(x.shape[1]),
                             np.ones(len(x))]
            curve = trajectory(d["weights"], features, p, y)
        stat = {u:ci(t) for u,t in curve.items()}
        for u, triple in meta["curve"].items():
            np.testing.assert_allclose(stat[u]["G"],triple,rtol=0,atol=2e-5)
        end = stat[str(FEEDBACK[-1])]
        for k in ("lost90","gain90","F","W","changed"):
            np.testing.assert_allclose(end[k],meta["levels"][k],rtol=0,atol=2e-5)
        np.testing.assert_allclose(stat["area"]["G"],meta["levels"]["avgS"],rtol=0,atol=2e-5)
        raw[name], levels[name] = curve, stat
    require(len(levels)==13, "incomplete arm collection")
    pairs = {a+"_minus_"+b:paired(ci,raw[a],raw[b]) for a,b in EDGES}
    return dict(levels=levels,paired=pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,required=True)
    dst = ap.parse_args().output
    folder = Path(os.environ["R27"])/"p2"
    new = Path(os.environ["NEW"])
    logs, split = design(Path(os.environ["P1"]))
    sha = json.loads((DATA/"fitting.json").read_bytes())["full"]["generator"]
    held = read_shards(new/"full","held",sha)
    result = dict(
        scope="Archived linear routers only. Same 256 development frames, 13 logs, 16 held "
              "keys. Curves indexed by logical feedback, area = trapezoid average. "
              "Triples = 100 x [mean, 95% lower, upper], paired log resampling, 10000 draws.",
        metrics="G greedy, J full stochastic policy, J3 top-three renormalized. Default S, "
                "_R uses S*F. dJ split by change of greedy class. dG=gained-given_back from "
                "per-frame key means. improved/worsened and same-key gain90/lost90 are "
                "unconditional shares. tv is total variation from start. mass_to_better is "
                "net probability shift toward classes above the initial greedy class in "
                "held mean S. The latter is descriptive, never used for updates.",
        runs={})
    for m in ("D0","neg"):
        for signal in ("S","R"):
            result["runs"][m+"-"+signal] = archive(m,signal,held,logs,split,folder,new)
    with dst.open("x") as f:
        json.dump(result,f,allow_nan=False)
        f.write("\n")
    print("PASS 52 fits, 468 greedy checkpoints, paired policy conversion diagnostics")


if __name__=="__main__":
    main()
