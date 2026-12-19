"""Paired statistics, denominators and log-level resampling. No inference or fitting."""

import numpy as np, json, os, csv, gzip, sys
from pathlib import Path

D = Path(os.environ.get("NOISE_INPUT", Path(__file__).resolve().parent))
O = Path(os.environ.get("NOISE_OUTPUT", D))
read = lambda p: json.loads(p.read_bytes())
pair = read(D / "paired.json")
rnd = read(D / "random.json")
N = len(pair)
assert N == 2048
tgt = np.array([r["target"] for r in pair], "f")


def arrays(name, s, rows):
    block = []
    dir = D / name / s
    assert (dir / "OK").exists()
    for i in range(16):
        with np.load(dir / f"{i:02d}.npz") as z:
            d = dict(z)
        check = D / "verify" / name / s
        if (check / "pass.json").is_file():
            with np.load(check / f"{i:02d}.npz") as z:
                assert np.array_equal(z["idx"], d["idx"])
                assert np.max(abs(z["score"] - d["score"])) < 1e-6
                assert (
                    np.array_equal(z["lane"], d["lane"])
                    and np.max(abs(z["xy"] - d["xy"])) < 1e-5
                )
                d.update(z)
        block.append(d)
    ix = {int(x): i for i, x in enumerate(np.concatenate([a["idx"] for a in block]))}
    assert (
        len(ix) == sum(len(q["idx"]) for q in block) == (3192 if name == "base1" else N)
    )
    order = [ix[r["idx"]] for r in rows]
    z = {k: np.concatenate([a[k] for a in block])[order] for k in block[0]}
    assert (
        z["token"].tolist() == [r["token"] for r in rows] and np.isfinite(z["p"]).all()
    )
    return z


def ok(s):
    return (s[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)


def ade(a, b):
    return np.linalg.norm(a[..., :2] - b[..., :2], axis=-1).mean(-1)


def mode(t, v, l):
    d = np.linalg.norm(
        np.diff(t, axis=-2, prepend=np.zeros((*t.shape[:-2], 1, 2))), axis=-1
    ).cumsum(-1)
    a = d[..., -1] - 4 * v
    b = d[..., 3] - v - d[..., -1] * 0.25
    return np.where(
        l >= 0, l * 9 + (1 + (a > 2) - (a < -2)) * 3 + (1 + (b > 0.5) - (b < -0.5)), -1
    )


def count(u):
    u = np.sort(u, axis=1)
    return (u[:, 0] >= 0).astype(int) + ((u[:, 1:] >= 0) & (u[:, 1:] != u[:, :-1])).sum(
        1
    )


def resample(rows):
    l, g = np.unique([r["log"].rsplit("_", 2)[0] for r in rows], return_inverse=True)
    w = np.random.default_rng(20261219).multinomial(
        len(l), np.full(len(l), 1 / len(l)), 5000
    )

    def ci(value, mask=None):
        v = value.astype(float).reshape(len(g), -1)
        m = np.ones_like(v) if mask is None else mask.reshape(v.shape).astype(float)
        sums = np.bincount(g, (v * m).sum(1))
        n = np.bincount(g, m.sum(1))
        den = w @ n
        return [
            sums.sum() / n.sum(),
            *np.percentile((w @ sums)[den > 0] / den[den > 0], [2.5, 97.5]),
        ]

    return len(l), ci


def diag(a):
    p = a["p"]
    y = a["score"]
    xy = a["xy"]
    l = a["lane"]
    m = mode(xy, a["v"][:, None], l)
    valid = ok(y)
    news = {}
    for k in (1, 4, 16, 64):
        news["max" + str(k)] = y[:, :k, 0].max(1) * 100
        news["modes" + str(k)] = count(np.where(valid[:, :k], m[:, :k], -1))
    for name, sl in [("det", slice(64)), ("native", slice(64, 80))]:
        news[name] = y[:, sl, 0].mean(1) * 100
        news[name + "_pass"] = valid[:, sl].mean(1)
        news[name + "_known"] = (m[:, sl] >= 0).mean(1)
    for name, sl in [("init", slice(96, 112)), ("later", slice(80, 96))]:
        news[name + "_ade"] = ade(xy[:, 64:80], xy[:, sl]).mean(1)
        news[name + "_flip"] = (valid[:, 64:80] != valid[:, sl]).mean(1)
        news[name + "_dscore"] = 100 * abs(y[:, 64:80, 0] - y[:, sl, 0]).mean(1)
    news["many"] = news["modes64"] >= 2
    return news


def coverage(a):
    u = a["p"][:, :64]
    xy = a["xy"]
    y = a["score"]
    l = a["lane"]
    v = ok(y)
    m = mode(xy, a["v"][:, None], l)
    dist = ade(tgt[:, :, None], u[:, None])
    track = ade(xy[:, 112:, None], xy[:, None, :64])
    hit = (dist <= 0.5) & v[:, None, :64]
    same = (
        (m[:, 112:, None] == m[:, None, :64])
        & v[:, None, :64]
        & (m[:, 112:, None] >= 0)
    )
    out = dict(
        valid=v[:, 112:],
        high=y[:, 112:, 0] >= 0.95,
        score=y[:, 112:, 0],
        mode=m[:, 112:],
        nearest=dist.min(-1),
        raw=(dist.min(-1) <= 0.5),
        track=((track <= 0.5) & v[:, None, :64]).any(-1),
        hits=hit.sum(-1),
        semantic=same.any(-1),
        both=(same & hit).any(-1),
    )
    for k in (1, 4, 16, 64):
        out["hit" + str(k)] = hit[:, :, :k].any(-1)
        out["sem" + str(k)] = same[:, :, :k].any(-1)
    return out


def stats(x):
    return {name: float(np.mean(v)) for name, v in x.items()}


def by(x, m):
    return float(x[m].mean()) if m.any() else None


def grouped(x, m):
    return {k: by(v, m) for k, v in x.items()}


def delta(x, y, ci, mask=None):
    return {k: ci(y[k].astype(float) - x[k].astype(float), mask) for k in x}


def calc():
    allrows = pair + rnd
    base = {s: arrays("base1", s, allrows) for s in "AB"}
    assert np.array_equal(base["A"]["z"], base["B"]["z"])
    for key in ("lane", "xy", "score"):
        assert np.allclose(
            base["A"][key][:N, 112:], base["B"][key][:N, 112:], atol=1e-6
        )
    ds = {s: diag({k: v[N:] for k, v in a.items()}) for s, a in base.items()}
    n, ci = resample(rnd)
    summary = dict(
        random=dict(
            n=len(rnd),
            logs=n,
            A=stats(ds["A"]),
            B=stats(ds["B"]),
            diff=delta(ds["A"], ds["B"], ci),
        )
    )
    n, ci = resample(pair)
    c = {s: coverage({k: v[:N] for k, v in a.items()}) for s, a in base.items()}
    ref = c["A"]
    valid = ref["valid"]
    known = (ref["mode"] >= 0) & valid
    summary["logs"] = n
    print("random", summary["random"], flush=True)
    y = {}
    for name, cols in [
        ("all", [0, 1, 2, 3]),
        ("nav", [0, 1]),
        ("sta", [2, 3]),
        ("high", [0, 1, 2, 3]),
        ("alternative", [1, 3]),
    ]:
        mask = np.broadcast_to(np.isin(np.arange(4), cols), valid.shape)
        if name == "high":
            mask = mask & ref["high"]
        m = mask & valid
        mk = mask & known
        rec = dict(n=int(mask.sum()), eligible=int(m.sum()), known=int(mk.sum()))
        for s, d in c.items():
            rec[s] = grouped(
                {
                    k: d[k]
                    for k in [
                        "raw",
                        "nearest",
                        "hit1",
                        "hit4",
                        "hit16",
                        "hit64",
                        "hits",
                        "track",
                    ]
                },
                m,
            )
            rec[s].update(
                grouped(
                    {k: d[k] for k in ["sem1", "sem4", "sem16", "sem64", "both"]}, mk
                )
            )
        rec["hit_ci"] = ci(c["B"]["hit64"] * 1.0 - c["A"]["hit64"], m)
        rec["semantic_ci"] = ci(c["B"]["semantic"] * 1.0 - c["A"]["semantic"], mk)
        y[name] = rec
    summary["coverage"] = y
    print("paired", y["all"], flush=True)
    for name, (a, b) in [("nav", (0, 1)), ("sta", (2, 3))]:
        distinct = known[:, a] & known[:, b] & (ref["mode"][:, a] != ref["mode"][:, b])
        y[name]["distinct"] = int(distinct.sum())
        for s, d in c.items():
            y[name]["both_modes_" + s] = by(
                d["semantic"][:, a] & d["semantic"][:, b], distinct
            )
    (O / "e1.json").write_text(json.dumps(summary, indent=2))
    if "--base" in sys.argv:
        return
    from detail19 import more

    more(D, O, base, c, summary, arrays, ade, ok, mode, by, ci, pair, tgt, ds, rnd)


if __name__ == "__main__":
    calc()
