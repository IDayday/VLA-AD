"""Post-hoc matched coverage. Restore the exact prior draws from the original sampler."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from analyze_pools import GROUP, SUP
from contrasts import intervals, digest

TOKENS = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
P1 = Path(os.environ["P1"])


def extract(path):
    with np.load(path / "private.npz") as d:
        sel = np.flatnonzero((d["fold"] == 2) & (d["turn"] == 0))
        ix = sel[np.argsort(d["row"][sel])]
        ids, pi, s, y, f = [d[k][ix] for k in ("row", "pi", "score", "y", "F")]
    assert y.shape == (len(ids), 145)
    np.testing.assert_array_equal(f, (s[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1))
    z = []
    for i, p in zip(ids, pi):
        seed = int.from_bytes(
            hashlib.sha256(f"route-18-{TOKENS[i]}".encode()).digest()[:8], "little"
        )
        z.append(np.random.default_rng(seed).choice(8, size=64, p=p / p.sum()))
    pairs = np.array(z)
    out = {}
    for name, j, req in (("prior", 17, pairs), ("rotation", 81, np.arange(64) % 8)):
        sl = slice(j, j + 64)
        c = y[:, sl]
        m = f[:, sl] & (req == c)
        for suffix, t in (("", 0.0), ("90", 0.90)):
            w = m & (s[:, sl, 0] >= t)
            good = (np.eye(8, dtype=bool)[c] & w[..., None]).any(1)
            out[name + "_count" + suffix] = good.sum(1)
            out[name + "_rate" + suffix] = w.mean(1)
            out[name + "_outside" + suffix] = (good & ~SUP[ids]).sum(1)
    return ids, pairs, out


def analyze(root, base, sub):
    src = P1 / "curves/50/D0-19" if sub == "pools" else base / "repeat/D0-0"
    sources = {
        "initial": src,
        "low": root / sub / "D0-128",
        "base": base / sub / "D0-128",
    }
    tables = {}
    for name, p in sources.items():
        rows, z, tab = extract(p)
        if not tables:
            ids = rows
            req = z
        np.testing.assert_array_equal(ids, rows)
        np.testing.assert_array_equal(z, req)
        tables[name] = tab
    ci = intervals(GROUP[ids])[0]

    def report(a):
        return {
            k: (np.asarray(ci(v)) / (1 if "_rate" in k else 100)).tolist()
            for k, v in a.items()
        }

    out = {k: report(t) for k, t in tables.items()}
    for x, y in (("low", "base"), ("low", "initial"), ("base", "initial")):
        out[x + "_minus_" + y] = report(
            {k: v - tables[y][k] for k, v in tables[x].items()}
        )
    out.update(
        frames=len(ids),
        logs=len(set(GROUP[ids])),
        source={k: digest(v / "private.npz") for k, v in sources.items()},
    )
    for name in ("initial", "base", "low", "low_minus_base", "low_minus_initial"):
        print(
            sub,
            name,
            np.round(out[name]["prior_count90"], 4),
            np.round(out[name]["rotation_count90"], 4),
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    a = p.parse_args()
    doc = {k: analyze(a.root, a.base, k) for k in ("pools", "repeat")}
    (a.root / "matched.json").write_text(
        json.dumps(doc, indent=2, allow_nan=False) + "\n"
    )
