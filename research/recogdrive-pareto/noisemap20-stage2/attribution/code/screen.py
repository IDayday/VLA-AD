"""Prefixes, transfer to independent noise streams and original request strata."""

from pathlib import Path
import json
import argparse
import numpy as np
import audit
from choice import METHODS
from fit_value import digest


def read(root, bank, frozen):
    src = bank / "scored.npz"
    assert (
        digest(src)
        == json.loads((audit.ROOT / "p2-allocation/50/checks.json").read_bytes())["D0"][
            "file"
        ]
    )
    with np.load(src) as raw:
        m = raw["fold"] == 2
        ids, g = raw["idx"][m], raw["log"][m]
        s = raw["score"][m, 1:].astype(float)
        f = raw["F"][m, 1:].astype(bool)
        y = raw["y"][m, 1:]
        b = raw["pi"][m].argmax(1)
        np.testing.assert_array_equal(raw["keys"], [239, 91, 137])
    assert len(ids) == 256 and len(set(g)) == 13
    with np.load(frozen) as v:
        row, fold, turn = v["parts"].T
        keep = np.flatnonzero((fold == 2) & (turn == 0))
        keep = keep[np.argsort(row[keep])]
        np.testing.assert_array_equal(row[keep], ids)
        z = {
            name: v["choices"][v["names"].tolist().index(name), keep].astype(int)
            for name in ("D0", "FullFP", "FullR", "D0hr")
        }
    np.testing.assert_array_equal(z["D0"], b)
    meta = json.loads((root / "heads/fit.json").read_bytes())
    assert meta["routes"] == digest(root / "heads/routes.npz")
    with np.load(root / "heads/routes.npz") as a:
        take = np.searchsorted(a["ids"], ids)
        np.testing.assert_array_equal(a["ids"][take], ids)
        for key in ("D0", "FullFP"):
            np.testing.assert_array_equal(a[key][take], z[key])
        for key in METHODS:
            z[key] = a[key][take]
    return s, f, y, g, z


def run(root, bank, frozen):
    s, f, y, g, z = read(root, bank, frozen)
    orig = json.loads((root / "pool.json").read_bytes())
    prefixes = {}
    for k in (2, 4, 8, 16):
        p = {}
        for name, q in z.items():
            block = audit.pool_report(
                s[:, :, :, :k], f[:, :, :, :k], y[:, :, :, :k], q, g
            )
            if k == 16 and name in orig:
                for m, a in block.items():
                    for j, val in a.items():
                        np.testing.assert_allclose(val, orig[name][m][j])
            p[name] = block
        prefixes[k] = p
    strata = {}
    b = z["D0"]
    for i in range(8):
        mask = b == i
        block = dict(rows=int(mask.sum()), logs=len(set(g[mask])))
        if mask.any():
            block["results"] = audit.pool_report(
                s[mask], f[mask], y[mask], b[mask], g[mask]
            )
        strata[i] = block
    diff = {}
    for name, q in z.items():

        def metrics(v):
            idx = (np.arange(len(v)), slice(None), v)
            h = y[idx] == v[:, None, None]
            ok = f[idx] & h
            val = s[idx]
            return dict(
                S=val[..., 0],
                F=f[idx],
                FH=ok,
                FHS=val[..., 0] * ok,
                FHP=val[..., 3] * ok,
                matched90=ok & (val[..., 0] >= 0.9),
            )

        old = metrics(z["FullFP"])
        new = metrics(q)
        delta = audit.summary({n: new[n].astype(float) - v for n, v in old.items()}, g)
        print(name, *[round(delta[n][0], 2) for n in new], flush=True)
        diff[name] = dict(delta=delta, switch=int((q != b).sum()))
    dest = root / "screen.json"
    assert not dest.exists()
    data = dict(
        names=list(z),
        prefixes=prefixes,
        native_by_class=strata,
        vs_FullFP=diff,
        frames=len(b),
        logs=13,
        keys=[91, 137],
        training_calls=0,
        replay_calls=0,
        source=digest(bank / "scored.npz"),
    )
    dest.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "bank", "frozen"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
