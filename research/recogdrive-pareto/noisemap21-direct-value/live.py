"""One real D0-200 decision from cached VLM features. Run scoring in a separate process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

KEYS = (91, 137)
SEEDS = (19, 37, 71)
K = (1, 8, 16)
FROZEN = "bc404f1f81d4a91066d280145d114e996f1ebb142c733ac07bf87fa3c724e9cc"
ARCHIVE = "7a307b4577d85a9c6079d20c8dc4e237fdf4571f4b8a75e76cc3880248774a59"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def decision(v, width):
    a = np.asarray(v)
    check(a.shape == (1,) and a.dtype.kind in "iu" and 0 <= a[0] < width, "invalid choice")
    return int(a[0])


def select_plan(obs, planner, k, decode):
    """decode(slot, requested_class) returns exactly one raw [8,3] trajectory."""
    check(k in K and obs.shape == (1, 1760) and np.isfinite(obs).all(), "inputs")
    native = int(obs[0, -8:].argmax())
    if k == 1:
        z = np.array([decision(planner.intent(obs), 8)])
    else:
        z = np.repeat(np.arange(8), k // 8)
    p = np.stack([decode(j, int(label)) for j, label in enumerate(z)])
    check(p.shape == (k, 8, 3) and np.isfinite(p).all(), "invalid poses")
    j = 0 if k == 1 else decision(planner.choose(obs, p[None].copy(), z[None].copy()), k)
    return p[j].copy(), int(z[j]), native, j


def plan_once(model, planner, x, eps):
    """x from curve.read, eps [K,6,1,8,3]. Sequential solves patch torch.randn_like."""
    import torch
    import curve
    import solo

    check(tuple(eps.shape[1:]) == (6, 1, 8, 3) and len(eps) in K, "DDIM noise")
    features = []

    def save(module, inputs):
        features.append(inputs[0].detach())

    with torch.inference_mode():
        head = model.action_head.route
        with head.register_forward_pre_hook(save), head[-1].register_forward_pre_hook(save):
            pi = curve.route(model, x).softmax(1)
        check([tuple(t.shape) for t in features] == [(1, 1560), (1, 192)], "route features")
        obs = torch.cat([*features, pi], 1).float().cpu().numpy()
        return select_plan(obs, planner, len(eps),
                           lambda j, z: solo.solve(model, x, eps[j].clone(), z))


def fingerprint(models, arm, k):
    h = hashlib.sha256()
    kind = "one" if k == 1 else "pool"
    for s in SEEDS:
        path = models / f"{kind}-{arm}-{s}.npz"
        with np.load(path, allow_pickle=False) as a:
            check(a["sha"].item() == FROZEN, "student / D0 mismatch")
        h.update(path.read_bytes())
    return h.hexdigest()


def generate(a):
    import torch
    import curve
    import extract
    import table
    from export_bridge import cohort
    from optimize import Planner

    check(0 <= a.rank < a.world <= 256, "sharding")
    dest = a.out / f"part-{a.rank}.npz"
    check(not dest.exists() and not (a.out / "scores.npz").exists(), "output exists")
    a.out.mkdir(parents=True, exist_ok=True)
    rows = cohort()[128:][a.rank::a.world]
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy", allow_pickle=False)
    check((Path(os.environ["FEATURE_LOCAL"]) / "complete").read_text()
          == hashlib.sha256(tokens.tobytes()).hexdigest(), "VLM feature cache")
    digest = fingerprint(a.models, a.arm, a.k)
    planner = Planner(a.models, a.arm)
    extract.device()
    model, stamp = table.load("D0")
    check(stamp == ARCHIVE, "D0-200 archive")
    plans, labels, native, chosen, elapsed = [], [], [], [], []
    for row in rows:
        token = str(tokens[row])
        x = curve.read(row, token)
        for key in KEYS:
            # The first slot matches the original width-one control stream exactly.
            noise = curve.rng(token, key, "control").standard_normal((a.k, 6, 1, 8, 3))
            eps = torch.as_tensor(noise, dtype=torch.float32, device="cuda")
            torch.cuda.synchronize()
            start = time.monotonic()
            p, z, base, j = plan_once(model, planner, x, eps)
            torch.cuda.synchronize()
            elapsed.append(time.monotonic() - start)
            plans.append(p)
            labels.append(z)
            native.append(base)
            chosen.append(j)
    with dest.open("xb") as f:
        np.savez(f, row=rows, keys=KEYS, rank=a.rank, world=a.world, arm=a.arm, k=a.k,
                 sha=stamp, digest=digest, plans=np.asarray(plans).reshape(-1,2,8,3),
                 z=np.asarray(labels).reshape(-1,2), native=np.asarray(native).reshape(-1,2),
                 chosen=np.asarray(chosen).reshape(-1,2), elapsed=np.asarray(elapsed).reshape(-1,2))


def join(folder, rows):
    parts = []
    for path in folder.glob("part-*.npz"):
        with np.load(path, allow_pickle=False) as a:
            parts.append(dict(a))
    parts.sort(key=lambda d: int(d["rank"]))
    check(len(parts) > 0 and len(set(rows)) == len(rows), "missing parts or duplicate rows")
    meta = {k: parts[0][k].item() for k in ("arm", "k", "world", "sha", "digest")}
    check(meta["world"] == len(parts) and meta["sha"] == ARCHIVE and meta["k"] in K, "archive")
    fields = {"plans": (2,8,3), "elapsed": (2,), "z": (2,), "chosen": (2,), "native": (2,)}
    for rank, d in enumerate(parts):
        check(d["rank"].item() == rank and all(d[k].item() == v for k,v in meta.items()),
              "inconsistent shards")
        np.testing.assert_array_equal(d["row"], rows[rank::len(parts)])
        np.testing.assert_array_equal(d["keys"], KEYS)
        for k, tail in fields.items():
            check(d[k].shape == (len(d["row"]), *tail) and np.isfinite(d[k]).all(), k)
        for k, width in (("z", 8), ("native", 8), ("chosen", meta["k"])):
            check(d[k].dtype.kind in "iu" and np.isin(d[k], np.arange(width)).all(), k)
        if meta["k"] == 1:
            np.testing.assert_array_equal(d["z"][:,0], d["z"][:,1])
        else:
            np.testing.assert_array_equal(d["z"], d["chosen"] // (meta["k"] // 8))
    order = np.concatenate([np.arange(len(rows))[r::len(parts)] for r in range(len(parts))]).argsort()
    return meta, {k:np.concatenate([d[k] for d in parts])[order] for k in fields}


def score(a):
    # Import simulation only here. Keep the old score_curve module resolution.
    import multiprocessing as mp
    import label
    from export_bridge import cohort
    from stats20 import GROUP, ci
    rows = cohort()[128:]
    meta, d = join(a.out, rows)
    dst = a.out / "scores.npz"
    report = a.out / "report.json"
    check(not dst.exists() and not report.exists(), "scores already exist")
    with mp.get_context("fork").Pool(a.workers, initializer=label.replay.init) as pool:
        y = np.stack(list(pool.imap(label.execute, zip(rows, d.pop("plans")))))
    check(y.shape == (256,2,9) and np.isfinite(y).all(), "score shape")
    np.testing.assert_array_equal(y[...,7], (y[...,[1,2,4,5,6]] >= .999999).all(-1))
    s,n,c,p,t,_,_,f,h = np.moveaxis(y, -1, 0)
    w = f * (d["z"] == h)
    metrics = dict(S=s, F=f, R=f*s, W=w, WS=w*s, W90=w*(s>=.90), NC=n, DAC=c, P=p, TTC=t)
    result = dict(**meta, keys=KEYS, levels=ci(metrics, GROUP[rows]),
                  frames=len(rows), generated=len(rows)*len(KEYS)*meta["k"],
                  latency_seconds_p50_p95=np.quantile(d["elapsed"],[.5,.95]).tolist())
    with dst.open("xb") as out:
        np.savez(out, row=rows, keys=KEYS, y=y, **d, **meta)
    with report.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(result["levels"]["S"])


if __name__ == "__main__":
    check(__debug__, "use Python without -O")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("models", type=Path)
    g.add_argument("arm", choices=["mse", "rank", "direct"])
    g.add_argument("out", type=Path)
    g.add_argument("--k", type=int, choices=K, default=1)
    g.add_argument("--rank", type=int, default=0)
    g.add_argument("--world", type=int, default=1)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    (generate if a.command == "generate" else score)(a)
