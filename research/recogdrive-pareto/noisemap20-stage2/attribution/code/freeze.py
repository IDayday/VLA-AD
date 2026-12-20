"""Freeze all pre-action decisions for the factorial comparison before scoring new generators."""

import argparse
from pathlib import Path
import json
import hashlib
import numpy as np
from generator_table import digest, sha, load, P1, NAV, HIGH
from audit import validate

ROUTES = ["D0", "FullFP", "H3"]


def random_requests(t, p):
    b = int.from_bytes(hashlib.sha256(f"route-18-{t}".encode()).digest()[:8], "little")
    return np.random.default_rng(b).choice(8, size=64, p=p / p.sum())


def order(row, take):
    s = row.argsort()
    out = s[np.searchsorted(row[s], take)]
    np.testing.assert_array_equal(row[out], take)
    return out


def lock(h):
    dest = h / "frozen"
    dest.mkdir(exist_ok=True)
    assert not (dest / "index.json").exists()
    sources = [P1 / "curves/50/D0-19", P1 / "grpo/pilot/repeat/D0-0"]
    old = json.loads((h / "direct-checks.json").read_bytes())
    labels = load("label")
    s = load("v1", HIGH.parent)
    f = (s[:, [1, 2, 4, 5, 6]] >= 0.999999).all(1)
    scene = np.repeat(
        np.arange(103288, dtype=np.int32), np.diff(load("offset", NAV)).astype(int)
    )
    key = scene * 8 + labels

    def count(mask):
        return np.bincount(key[mask], minlength=103288 * 8).reshape(-1, 8)

    avail = count(f) > 0
    high = count(f & (s[:, 0] >= 0.90)) > 0
    support = load("support")
    assert (avail <= support).all() and (high <= avail).all()
    tokens = load("tokens", NAV)
    groups = load("group")
    split = load("split")
    result = []
    for fold, src in enumerate(sources):
        df = h / f"outcomes-{fold}.npz"
        assert sha(df) == old[fold]["outcome"]
        target = dest / f"panel-{fold}.npz"
        with np.load(df) as a, np.load(src / "private.npz") as c:
            ids = a["ids"]
            n = len(ids)
            ix = order(c["row"], ids)
            assert np.all(c["fold"][ix] == 2) and np.all(c["turn"][ix] == 0)
            pi = c["pi"][ix]
            col = [a["names"].tolist().index(k) for k in ROUTES]
            req = a["z"][:, col]
            np.testing.assert_array_equal(req[:, 0], pi.argmax(1))
            assert (split[ids] == 1).all() and not set(groups[ids]) & set(
                groups[split == 0]
            )
            plans = np.stack(
                [random_requests(str(tokens[i]), p) for i, p in zip(ids, pi)]
            ).astype("i1")
            control = np.column_stack(
                [
                    np.tile(np.arange(8), (n, 2)),
                    req[:, 0],
                    plans,
                    np.tile(np.arange(8), (n, 8)),
                ]
            ).astype("i1")
            assert control.shape == (n, 145)
            stats = np.concatenate(
                [c["score"][ix], c["F"][ix, :, None], c["y"][ix, :, None]], axis=-1
            )
            validate(stats[..., :7], stats[..., 7].astype(bool), stats[..., 8])
            direct = a["y"][:, col]
            np.savez(
                target,
                ids=ids,
                logs=groups[ids],
                pi=pi,
                control=control,
                route=req,
                keys=a["keys"],
                routes=ROUTES,
                probability=plans,
                witnessed=support[ids],
                passed=avail[ids],
                high=high[ids],
                direct=direct,
                baseline=stats,
            )
            result.append(
                dict(
                    rows=n,
                    logs=len(set(groups[ids])),
                    keys=a["keys"].tolist(),
                    routes=ROUTES,
                    rooms=[int(u[ids].sum()) for u in [support, avail, high]],
                    request=digest(req),
                    control=digest(control),
                    frozen=sha(target),
                    baseline=sha(src / "private.npz"),
                    direct=sha(df),
                )
            )
            print(n, result[-1]["rooms"], result[-1]["request"][:8])
    with (dest / "index.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    lock(p.parse_args().root)
