import sys, os, json, time, hashlib, csv
from pathlib import Path
import numpy as np
from data19 import get, put, ok, join, root as W

X = Path(os.environ["PILOT82"])
here = Path(__file__).resolve().parents[1]
samples = get(X / "samples.json")


def group(r):
    return r["log"].rsplit("_", 2)[0]


fold = {group(r): key for key in ("pilot", "fit", "cal", "eval") for r in samples[key]}
assert len(fold) == sum(
    len(set(map(group, samples[k]))) for k in ("pilot", "fit", "cal", "eval")
)


def digest(rows):
    return hashlib.sha256(
        json.dumps(
            [(r["idx"], r["token"], group(r)) for r in rows], separators=(",", ":")
        ).encode()
    ).hexdigest()


def load(folder, rows, *keys):
    z = []
    for p in sorted(folder.glob("??.npz")):
        with np.load(p) as a:
            z.append({k: a[k] for k in ("idx", "token", *keys)})
    assert len(z) == 16
    return join(z, rows)


def pool(rows, fn, count=5000):
    g = np.unique(list(map(group, rows)), return_inverse=True)[1].ravel()
    n = np.bincount(g)
    w = np.random.default_rng(190024).multinomial(
        len(n), np.ones(len(n)) / len(n), count
    )
    a = np.asarray(fn).reshape(len(g), -1).mean(1)
    totals = np.bincount(g, a)
    b = (w @ totals) / (w @ n)
    return dict(
        n=len(a),
        logs=len(n),
        mean=a.mean(),
        ci=np.percentile(b, [2.5, 97.5]),
        s=(totals / n).std(ddof=1),
        sums=np.column_stack([n, totals]),
    )


def csvwrite(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        for a in rows:
            w.writerow(
                {
                    k: json.dumps(
                        v, default=lambda x: x.tolist(), separators=(",", ":")
                    )
                    if isinstance(v, (dict, list, np.ndarray))
                    else v
                    for k, v in a.items()
                }
            )


if __name__ == "__main__":
    a = get(here.parent / "noisemap19-icml-results/split.json")
    for key, v in samples.items():
        assert digest(v) == a["splits"][key]["sha256"]
    put(W / "samples.json", samples)
    put(
        W / "split.json",
        dict(
            source="c4866d1d5d8072b409b17be0a30de0cf48187ef6",
            prior=a["splits"],
            status="NavTrain development only",
            missing_groups=162 - len(fold),
        ),
    )
