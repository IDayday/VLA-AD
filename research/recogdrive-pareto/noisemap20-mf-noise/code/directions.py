"""Conditional Gaussian score moments from two independent train-only balanced streams."""
import argparse
from pathlib import Path
import numpy as np
from held_policy import BASE, BANK, sha, load_json, write_json
from train_audit import inputs
from route import batches


def fit(train, features, logs):
    outputs = {
        "same_frame": train.copy(),
        "class": np.zeros_like(train),
        "obs": np.zeros_like(train),
    }
    y = train.reshape(len(train), -1)
    a = features.T @ features
    b = features.T @ y
    for log in np.unique(logs):
        held = logs == log
        n = len(logs) - int(held.sum())
        u, v = features[held], y[held]
        assert 0 < n < len(logs)
        outputs["class"][held] = train[~held].mean(0)
        M = a - u.T @ u + 0.01 * n * np.eye(features.shape[1])
        V = b - u.T @ v
        outputs["obs"][held] = (u @ np.linalg.solve(M, V)).reshape(-1, *train.shape[1:])
    return outputs


def average(a, weights):
    assert a.shape == weights.shape
    return float((a * weights).sum(1).mean())


def read_balanced(run, seed, weights):
    cfg = load_json(run / "config.json")
    assert cfg["arms"][-1] == "balanced" and cfg["train"] == 570
    trace = load_json(run / str(seed) / "complete.json")
    assert trace["step"] == 1600 and trace["slots"] == 1638400
    steps = batches(seed)
    totals = np.zeros((570, 8, 48))
    visits = np.zeros(570, int)
    sums = {}
    for item in trace["blocks"]:
        first, last = item["first"], item["last"]
        f = run / str(seed) / f"b{first:04d}-{last:04d}.npz"
        assert item["file"] == sha(f)
        with np.load(f) as d:
            assert np.array_equal(d["idx"], steps[first - 1 : last])
            i = d["idx"].reshape(-1)
            assert np.all(d["z"][:, 3] == np.repeat(np.arange(8), 2))
            eps = d["eps"][:, 3].reshape(-1, 8, 2, 24).astype(float)
            metrics = d["score"][:, 3].reshape(-1, 8, 2, 9)
            assert np.all(d["q"][:, 3] == 1 / 8)
        assert eps.shape[0] == len(i) == 400
        R = metrics[..., 0] * metrics[..., 7]
        h = np.concatenate([eps, (eps**2 - 1) / np.sqrt(2)], axis=-1)
        dr = R[..., 0] - R[..., 1]
        delta = 0.5 * dr[..., None] * (h[..., 0, :] - h[..., 1, :])
        fixed = ((R - 0.7)[..., None] * h).mean(2)
        shrink = 0.5 * (fixed + delta)
        np.add.at(totals, i, delta)
        np.add.at(visits, i, 1)
        data = {
            "different": abs(dr) > 1e-12,
            "F_switch": metrics[..., 0, 7] != metrics[..., 1, 7],
            "over02": abs(dr) > 0.02,
            "abs_diff": abs(dr),
            "conditional_variance": 0.5 * dr**2,
        }
        for key, g in zip(["fixed", "other", "half"], [fixed, delta, shrink]):
            data["square_" + key] = (g**2).sum(-1)
        for k, a in data.items():
            sums.setdefault(k, np.zeros((570, 8)))
            np.add.at(sums[k], i, a)
    assert visits.min() > 0 and visits.sum() == 25600
    detail = {
        tag: {k: average(s / visits[:, None], w) for k, s in sums.items()}
        for tag, w in weights.items()
    }
    stats = dict(
        seed=seed,
        visits=int(visits.sum()),
        least=int(visits.min()),
        most=int(visits.max()),
        calls=int(visits.sum()) * 16,
        receipt=sha(run / str(seed) / "complete.json"),
        moments=detail,
    )
    return totals / visits[:, None, None], stats


def unit(x):
    a = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, a, out=np.zeros_like(x), where=a > 0)


def compute(run):
    x, b = inputs()
    x = unit(x)
    p = np.exp(b)
    with np.load(BANK / "train-91.npz") as r:
        logs = r["log"]
        assert r["token"].tolist() == (BANK / "train.txt").read_text().splitlines()
        pi = np.maximum(r["pi"], 1.0e-5)
        np.testing.assert_allclose(p, pi / pi.sum(1, keepdims=True), atol=3e-6)
    assert len(x) == len(logs) == 570 and len(np.unique(logs)) == 81
    weights = {"prior": p, "uniform": np.zeros_like(p) + 0.125}
    (a, s), (b, t) = [read_balanced(run, seed, weights) for seed in [19, 37]]
    m, h = [fit(v, x, logs) for v in [a, b]]
    panels = {}
    for name, w in weights.items():
        moments = {
            k: 0.5 * (s["moments"][name][k] + t["moments"][name][k])
            for k in s["moments"][name]
        }
        outcomes = {}
        for tag, part in [
            ("joint", slice(None)),
            ("mean", slice(0, 24)),
            ("scale", slice(24, 48)),
        ]:
            table = {}
            for method in m:
                f = (unit(m[method][..., part]) * b[..., part]).sum(-1)
                g = (unit(h[method][..., part]) * a[..., part]).sum(-1)
                col = 0.5 * (f + g)
                logmean = np.array(
                    [
                        (w[logs == j] * col[logs == j]).sum(1).mean()
                        for j in np.unique(logs)
                    ]
                )
                table[method] = dict(
                    from19=average(f, w),
                    from37=average(g, w),
                    mean=average(col, w),
                    logs_mean=float(logmean.mean()),
                    positive_logs=int((logmean > 0).sum()),
                    by_class=col.mean(0).tolist(),
                )
            cross = (a[..., part] * b[..., part]).sum(-1)
            outcomes[tag] = dict(direction=table, cross_square=average(cross, w))
        panels[name] = dict(pair=moments, derivative=outcomes)
    return dict(
        train=570, logs=81, seeds=[s, t], draws=s["calls"] + t["calls"], results=panels
    )


def test():
    r = np.random.default_rng(42)
    x = unit(r.normal(size=(17, 5)))
    logs = r.integers(0, 5, len(x))
    t = r.normal(size=(17, 3, 4))
    a = fit(t, x, logs)
    for log in np.unique(logs):
        omit = logs == log
        b = t.copy()
        b[omit] += r.normal(size=b[omit].shape)
        y = fit(b, x, logs)
        for k in ["class", "obs"]:
            np.testing.assert_allclose(a[k][omit], y[k][omit], atol=1.0e-11)
    np.testing.assert_array_equal(unit(np.zeros_like(t)), 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    opt = ap.parse_args()
    test()
    study = compute(BASE / "fixed")
    write_json(opt.output, study)
    for k, z in study["results"].items():
        print(k, "pair", {a: round(v, 6) for a, v in z["pair"].items()})
        for j, entry in z["derivative"].items():
            print(
                j,
                "square",
                round(entry["cross_square"], 6),
                {
                    a: (round(v["mean"], 6), v["positive_logs"])
                    for a, v in entry["direction"].items()
                },
            )
