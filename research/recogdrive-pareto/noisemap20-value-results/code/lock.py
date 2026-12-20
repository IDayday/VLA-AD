"""Choose thresholds on the training-log holdout only and lock all external decisions."""
import sys, time
import torch
import numpy as np
from stats20 import *
import switch_value as sw, fit_value as orig
from choice import calculate

torch.set_num_threads(1)
src = ROOT / "full"
ids, x, _, held, v, tr, va, g, h = orig.inputs(src)
assert (len(tr), len(va)) == (6546, 1646)
a = np.load(src / "labels.npz")
y = a["score"][a["row"].argsort(), :24].reshape(-1, 3, 8, 9)[va]
logs = g[ids[va]]
pi = torch.cat([x[va], v])[:, -8:].numpy()
r = pi.argmax(1)
n = len(va)
b = r[:n]
base = select(y, b)


def infer(folder):
    pred = []
    for seed in orig.SEEDS:
        ck = torch.load(
            folder / f"readout-{seed}.pt", map_location="cpu", weights_only=True
        )
        assert ck["generator"] == h and seed == ck["seed"]
        m = orig.Readout()
        m.load_state_dict(ck["model"])
        m.eval()
        with torch.no_grad():
            pred.append(
                m(
                    ((torch.cat([x[va], v]) - ck["mean"]) / ck["sd"]).clamp(-6, 6)
                ).numpy()
            )
    return np.mean(pred, 0)


pred = infer(src)
t = json.loads((ROOT / "heads/fit.json").read_text())["threshold"]
z, gap, _, _ = calculate(pred, infer(ROOT / "heads"), pi, t["cutoff"])
np.testing.assert_array_equal(r, z["D0"])
for k in z:
    np.testing.assert_array_equal(z[k][n:], np.load(ROOT / "heads/routes.npz")[k])
z["FullR"] = pred[:, :, 0].argmax(1)
doc = dict(
    generator=h, split=[len(tr), n, len(held)], H4=t, grid={}, match={}, calibration={}
)


def calibration(est, y, b, q):
    out = {}
    for j, k in enumerate(sw.NAMES[5:], 5):
        val = est[np.arange(len(b)), q, j]
        actual = sw.targets(y, b)[np.arange(len(b)), q, j]
        rec = []
        for lo, hi in zip(
            [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5],
            [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.00001],
        ):
            op = (q != b) & (val >= lo) & (val < hi)
            if op.any():
                rec.append(
                    [lo, int(op.sum()), float(val[op].mean()), float(actual[op].mean())]
                )
        out[k] = rec
    return out


def load(mode, fold="main"):
    fs = [np.load(ROOT / "switch" / f"{mode}-{s}-{fold}.npz") for s in orig.SEEDS]
    for f in fs:
        assert f["sha"] == h
        np.testing.assert_array_equal(f["held"], fs[0]["held"])
        if fold == "main":
            np.testing.assert_array_equal(f["valid"], ids[va])
            np.testing.assert_array_equal(f["held"], held)
    a = np.mean([f["pred"] for f in fs], 0)
    return (
        np.pad(a, ((0, 0), (0, 0), (0, 9 - a.shape[-1]))),
        fs[0]["held"],
        [int(f["epoch"]) for f in fs],
    )


limits = [(1.0, 1.0, 1.0), (0.05, 0.03, 0.1), (0.02, 0.01, 0.05)]
margins = {"FullFP": gap}


def act(p, c):
    return sw.route(
        p,
        r,
        min_gain=c[0],
        penalty=c[1],
        max_fail=c[2],
        max_dac=c[3],
        max_old_high_loss=c[4],
    )


for mode in ["V1", "V2", "V3", "shift"]:
    p, _, epochs = load(mode)
    choices = []
    for gain in [0.0, 0.01, 0.03]:
        for pen in [0, 1] if mode in ("V3", "shift") else [0]:
            for lim in limits if mode in ("V3", "shift") else limits[:1]:
                c = [gain, pen, *lim]
                q = act(p, c)
                m = select(y, q[:n])
                d = ci({k: m[k] - base[k] for k in ["S", "F", "W", "WS"]}, logs)
                choices.append(
                    dict(config=c, delta=d, count=int((q[:n] != b).sum()), passes=ok(d))
                )
    best = max(
        (i for i in choices if i["passes"]),
        key=lambda a: (a["delta"]["S"][0], -a["count"]),
        default=None,
    )
    z[mode] = act(p, best["config"]) if best else r.copy()
    doc["grid"][mode] = dict(epochs=epochs, chosen=best, points=choices)
    margins[mode] = p[np.arange(len(r)), z[mode], 0]
    if mode == "V3":
        z["ungated"] = act(p, [best["config"][0] if best else 0, 0, 1, 1, 1])
        doc["calibration"]["holdout"] = calibration(p[:n], y, b, z["ungated"][:n])
        main = p
    if mode == "shift":
        z["shift_same"] = (
            act(p, doc["grid"]["V3"]["chosen"]["config"])
            if doc["grid"]["V3"]["chosen"]
            else r.copy()
        )
        doc["risk_coupling"] = {
            k: float(
                np.corrcoef(
                    main[:n, :, j][b[:, None] != np.arange(8)],
                    p[:n, :, j][b[:, None] != np.arange(8)],
                )[0, 1]
            )
            for j, k in enumerate(sw.NAMES)
            if j >= 5
        }
target = int((z["V3"][:n] != b).sum())
for k in ("FullFP", "V1", "V2"):
    gap = margins[k]
    values = gap[:n][z[k][:n] != b]
    cuts = np.r_[np.unique(values), 1e6]
    ns = len(values) - np.searchsorted(np.sort(values), cuts)
    c = cuts[np.lexsort((ns, np.abs(ns - target)))[0]]
    z[k + "_matched"] = np.where(gap >= c, z[k], r)
    doc["match"][k] = dict(
        cutoff=float(c), target=target, actual=int((z[k + "_matched"][:n] != b).sum())
    )
doc["holdout"] = {k: float((q[:n] != b).mean()) for k, q in z.items()}
dump(ROOT / "lock.json", doc)
np.savez(ROOT / "routes.npz", row=held, sha=h, **{k: q[n:] for k, q in z.items()})
print("locked", sha(ROOT / "lock.json"), doc["holdout"])
if "--oof" in sys.argv:
    pred = []
    idx = []
    for fold in range(3):
        a, refs, _ = load("V3", str(fold))
        pred.append(a[-len(refs) :])
        idx.extend(refs)
    np.testing.assert_array_equal(sorted(idx), sorted(ids[tr]))
    ix = np.searchsorted(ids, idx)
    a = np.concatenate(pred)
    b = x[ix, -8:].numpy().argmax(1)
    y = np.load(src / "labels.npz")
    s = y["score"][y["row"].argsort(), :24].reshape(-1, 3, 8, 9)[ix]
    q = sw.route(
        a, b, min_gain=0, penalty=0, max_fail=1, max_dac=1, max_old_high_loss=1
    )
    dump(
        ROOT / "oof.json",
        dict(
            rows=len(q),
            logs=len(set(g[idx])),
            switch=int((q != b).sum()),
            bins=calibration(a, s, b, q),
        ),
    )
