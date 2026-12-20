from pathlib import Path
import os, json, hashlib
import numpy as np

ROOT = Path(os.environ["NEW"])
P1 = Path(os.environ["P1"])
GROUP = np.load(P1 / "design/group.npy")
weights = {}


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        obj, indent=1, allow_nan=False, ensure_ascii=False, default=lambda x: x.tolist()
    )
    path.write_text(text + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def groups(data, logs):
    _, i = np.unique(logs, return_inverse=True)
    a = np.column_stack(
        [
            np.asarray(x, dtype=float).reshape(len(logs), -1).mean(1)
            for x in data.values()
        ]
    )
    assert np.isfinite(a).all()
    return np.stack([a[i == k].mean(0) for k in range(i.max() + 1)])


def ci(data, logs, scale=100):
    g = groups(data, logs)
    n = len(g)
    if n not in weights:
        # Equivalent multinomial counts for paired resampling of whole logs.
        weights[n] = (
            np.random.default_rng(1957).multinomial(n, np.ones(n) / n, 10000) / n
        )
    q = np.quantile(weights[n] @ g, [0.025, 0.975], axis=0)
    return dict(zip(data, (np.vstack([g.mean(0), q]).T * scale).tolist()))


def change(a, b):
    return {k: a[k].astype(float) - b[k] for k in a if k in b}


def select(y, z):
    a = y[np.arange(len(z)), :, z]
    s, n, d, p, t, c, h, f, b = np.moveaxis(a, -1, 0)
    w = f * (b == z[:, None])
    return dict(
        S=s,
        F=f,
        NC=n,
        DAC=d,
        P=p,
        TTC=t,
        comfort=c,
        direction=h,
        R=f * s,
        W=w,
        WS=w * s,
        WP=w * p,
        W80=w * (s >= 0.8),
        W90=w * (s >= 0.9),
    )


def ok(d):
    return d["S"][1] > 0 and d["F"][1] >= -1 and d["W"][1] >= -1 and d["WS"][1] >= -0.5
