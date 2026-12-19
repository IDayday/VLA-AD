"""Locked joins and statistics. Never import a legacy analysis script with side effects."""

import os, json, csv, hashlib, time
import numpy as np
from pathlib import Path

root = Path(os.environ["RUN_ROOT"]).resolve()
old = Path(os.environ["NOISE_INPUT"]).resolve()
kit = Path(os.environ["K"]).resolve()
get = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def put(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    s = (
        json.dumps(
            d,
            ensure_ascii=False,
            allow_nan=False,
            indent=1,
            default=lambda x: x.tolist(),
        )
        + "\n"
    )
    if p.exists():
        assert p.read_text() == s, p
    else:
        p.write_text(s)


def csvout(p, arr):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, list(arr[0]))
        w.writeheader()
        w.writerows(arr)


def rows(extra=False, name="paired"):
    src = root / "extra" if extra else old
    ref = src if extra else kit.parent / "code/noisemap19"
    p = src / (name + ".json")
    assert sha(p) == get(ref / "cohort.json")[name + "_sha256"]
    q = get(p)
    assert len({r["token"] for r in q}) == len(q) == len({r["idx"] for r in q})
    return q


def shard(phase, arm, i, extra=False):
    src = root / "extra" if extra else old
    path = src / phase / arm / f"{i:02d}.npz"
    with np.load(path) as a:
        d = dict(a)
    if not extra:
        assert (path.parent / "OK").exists()
        chk = src / "verify" / phase / arm
        assert (chk / "pass.json").exists()
        with np.load(chk / path.name) as v:
            assert np.array_equal(d["idx"], v["idx"])
            assert np.max(abs(d["score"] - v["score"])) < 1e-6
            assert np.max(abs(d["xy"] - v["xy"])) < 1e-5 and np.array_equal(
                v["lane"], d["lane"]
            )
            d.update(v)
    return d


def join(parts, rr, key="idx"):
    ids = np.concatenate([p[key] for p in parts])
    ix = {int(v): j for j, v in enumerate(ids)}
    assert len(ix) == len(ids)
    order = [ix[r["idx"]] for r in rr]
    a = {k: np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    assert a["token"].tolist() == [r["token"] for r in rr]
    return a


def archive(phase, arm, rr, extra=False):
    return join([shard(phase, arm, i, extra) for i in range(16)], rr)


def logs(rr):
    return np.unique([r["log"].rsplit("_", 2)[0] for r in rr], return_inverse=True)


def ok(s):
    return (s[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)


def ade(p, q):
    return np.linalg.norm(p[..., :2] - q[..., :2], axis=-1).mean(-1)


def dist(p):
    return np.linalg.norm(
        np.diff(p[..., :2], axis=-2, prepend=np.zeros((*p.shape[:-2], 1, 2))), axis=-1
    ).cumsum(-1)


def features(p, v):
    x = dist(p)
    return x[..., -1] - 4 * v, x[..., 3] - v - 0.25 * x[..., -1]


def mode(p, v, l):
    a, b = features(p, v)
    return np.where(
        l >= 0, l * 9 + 3 * (1 + (a > 2) - (a < -2)) + (1 + (b > 0.5) - (b < -0.5)), -1
    )


def bootstrap(rr):
    keys, g = logs(rr)
    n = len(keys)
    w = np.random.default_rng(20261219).multinomial(n, np.ones(n) / n, size=5000)

    def ci(x, m):
        x = np.asarray(x, dtype=float).reshape(len(rr), -1)
        m = np.broadcast_to(np.asarray(m, bool).reshape(len(rr), -1), x.shape)
        if not m.any():
            return None
        den = np.bincount(g, m.sum(1), minlength=n)
        num = np.bincount(g, np.where(m, x, 0.0).sum(1), minlength=n)
        d = w @ den
        use = d > 0
        return [
            float(num.sum() / den.sum()),
            *np.percentile((w @ num)[use] / d[use], [2.5, 97.5]),
        ]

    return ci


def refs(rr, b, i=None):
    t = np.array([r["target"] for r in rr], "f")
    s = b["score"]
    l = b["lane"][:, 112:116]
    xy = b["xy"][:, 112:116]
    m = mode(xy, b["v"][:, None], l)
    v = ok(s[:, 112:116])
    y = dict(
        t=t, xy=xy, l=l, v=b["v"], valid=v, m=m, known=v & (m >= 0), score=s[:, 112:116]
    )
    if i is not None:
        assert np.array_equal(t, i["target"][:, :4])
        direct = (
            (ade(b["p"][:, None, :64], t[:, :, None]) <= 0.5) & ok(s[:, :64])[:, None]
        ).any(-1)
        recovered = (ade(i["p"][:, :4], t) <= 0.5) & ok(i["score"][:, :4])
        y.update(
            direct=direct,
            recovered=recovered,
            saved=~direct & recovered & v,
            z=i["z"][:, :4],
            anchor=i["p"][:, :4],
        )
    return y


def cache(extra=False):
    with np.load(root / ("extra" if extra else "orig") / "targets.npz") as a:
        return dict(a)


def prepare(extra):
    rr = rows(extra)
    a = refs(rr, archive("base1", "B", rr, extra), archive("inv2", "B", rr, extra))
    y = root / ("extra" if extra else "orig")
    y.mkdir(exist_ok=True)
    if not extra:
        assert [a[k].sum() for k in ["valid", "known", "saved"]] == [7446, 6956, 4087]
    print(len(rr), len(logs(rr)[0]), [a[k].sum() for k in ["valid", "known", "saved"]])
    with (y / "targets.npz").open("xb") as f:
        np.savez(f, **a)


if __name__ == "__main__":
    import sys

    prepare(sys.argv[1] == "extra")
