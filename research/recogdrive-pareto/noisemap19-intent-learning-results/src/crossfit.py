"""P2 calibration. Neither test rows nor development rows are read by this program."""
from pathlib import Path
import os, time, sys, random, json
import numpy as np
from types import SimpleNamespace
import torch
import train8, cache8, bridge, dit, maneuvers as mf


def partitions(train):
    names, inv, count = np.unique(
        [r["log"] for r in train], return_inverse=True, return_counts=True
    )
    order = np.argsort(-count, kind="stable")
    sizes = np.zeros(8, int)
    lab = np.zeros(len(count), int)
    for i in order:
        j = sizes.argmin()
        lab[i] = j
        sizes[j] += count[i]
    return lab[inv.ravel()]


def run(dest, f):
    start = time.monotonic()
    rows = cache8.load("train")
    split = partitions(rows)
    fit = [r for i, r in enumerate(rows) if split[i] != f]
    ids = np.flatnonzero(split == f)
    hold = [rows[j] for j in ids]
    assert not set(r["log"] for r in hold) & set(r["log"] for r in fit)
    mf.prepare(fit)
    prior = mf.fit_gaussians(fit)
    torch.manual_seed(19)
    model, get = bridge.create()
    opt = SimpleNamespace(seed=19, lr=0.001, epochs=8, batch=4, dropout=0.1)
    pr = train8.route(
        train8.features(fit, get, 4),
        mf.router_targets(fit),
        train8.features(hold, get, 4),
        model.ddim_t.device,
        dest,
        opt.seed,
    )
    start_fit = time.monotonic()
    net, steps = train8.train_arm(model, get, "balanced", fit, prior, opt, dest)
    training = time.monotonic() - start_fit
    y = []
    curve = []
    selected = []
    diag = []
    for i, r in zip(ids, hold):
        # Independent keys for a census of all classes and 16 repeated draws of a preselected class.
        k = int(np.random.default_rng(116300 + i).integers(8))
        req = np.r_[0:8, np.full(16, k)]

        def draw(j):
            z = mf.encoding(req[j : j + 4], "balanced", prior)
            return (
                dit.sample(
                    model,
                    net,
                    get([r["row"]] * 4),
                    z,
                    (370000000 + i * 32 + np.arange(j, j + 4)).tolist(),
                )
                .cpu()
                .numpy()
            )

        p = np.concatenate([draw(j) for j in range(0, 24, 4)])
        v = cache8.replay8([r["row"]] * 24, p)
        hit = (mf.classify(v["track"]) == req) & v["F"] & (v["PDMS"] >= 0.90)
        y.append(hit[:8])
        curve.append(np.maximum.accumulate(hit[8:]))
        selected.append(k)
        diag.append(v["PDMS"].mean())
    np.savez(dest / "held.npz", ids=ids, prob=pr, y=y, curve=curve, selected=selected)
    train8.save(
        dest / "run.json",
        dict(
            fold=f,
            train=len(fit),
            held=len(ids),
            updates=steps,
            train_s=training,
            total_s=time.monotonic() - start,
            requests=len(ids) * 24,
        ),
    )


if __name__ == "__main__":
    dest = Path(os.environ["RUN_ROOT"])
    dest.mkdir(parents=True)
    run(dest, int(sys.argv[1]))
