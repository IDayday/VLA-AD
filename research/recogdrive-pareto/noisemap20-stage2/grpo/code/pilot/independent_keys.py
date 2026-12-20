"""Class choice with and without outcome access. Evaluate on common held control draws."""

from pathlib import Path
import argparse
import json
import numpy as np
from choice_headroom import read
from analyze_pools import P1, GROUP
from contrasts import intervals, digest


def held(folder, name, ids):
    root = folder / name
    if folder.name == "pools" and name == "D0-0":
        root = P1 / "curves" / "50" / "D0-19"
    path = root / "private.npz"
    with np.load(path) as q:
        use = np.flatnonzero((q["fold"] == 2) & (q["turn"] == 0))
        use = use[np.argsort(q["row"][use])]
        np.testing.assert_array_equal(ids, q["row"][use])
        n = len(ids)
        ok = q["F"][use, :16].reshape(n, 2, 8)
        v = q["score"][use, :16].reshape(n, 2, 8, 7)
        y = q["y"][use, :16].reshape(n, 2, 8)
        np.testing.assert_array_equal(ok, (v[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1))
        a = dict(
            PDMS=v[..., 0], R=ok * v[..., 0], F=ok, progress=v[..., 3], NC=v[..., 1]
        )
        if q["score"].shape[1] == 145:
            a.update(
                M=(y == np.arange(8)) * ok, MR=(y == np.arange(8)) * ok * v[..., 0]
            )
        else:
            for x in a.values():
                np.testing.assert_allclose(
                    x, np.repeat(x[:, :, :1], 8, axis=2), atol=1e-5
                )
        return a, digest(path)


def audit(folder, arm):
    fold = int(folder.name == "repeat")
    ids, pi, pool, sha = read(folder, arm)
    ci, _ = intervals(GROUP[ids])
    original = pi.argmax(-1)
    z = dict(original=original)
    for goal in ("PDMS", "R", "MR"):
        vals = pool[goal].mean(1)
        z["outcome_" + goal] = np.where(
            vals == vals.max(-1, keepdims=True), pi, -1
        ).argmax(-1)
    carried = P1 / "matched-value" / "50" / f"scored-{fold}.npz"
    with np.load(carried) as src:
        j = src["ids"].argsort()
        np.testing.assert_array_equal(ids, src["ids"][j])
        names = src["names"].tolist()
        np.testing.assert_array_equal(original, src["z"][j, names.index("D0")])
        for k in ["VR", "FullFP", "MatchFloor", "MatchOnly"]:
            z[k] = src["z"][j, names.index(k)]
    for alt in ["HR"]:
        d = folder.parent / "eval" / f"{alt}-0-{fold}.npz"
        with np.load(d) as q:
            j = q["ids"].argsort()
            np.testing.assert_array_equal(ids, q["ids"][j])
            z[alt] = q["z"][j]
    estimates = {}
    tab, proof = held(folder, arm, ids)
    assert sha == proof
    for key, u in z.items():
        assert u.shape == (len(ids),) and np.isin(u, np.arange(8)).all()
        estimates[key] = {k: v[np.arange(len(ids)), :, u] for k, v in tab.items()}
    for other in ["A-128", "B-128"]:
        data, _ = held(folder, other, ids)
        estimates[other] = {k: v[:, :, 0] for k, v in data.items()}
    vals = {m: {k: ci(a) for k, a in row.items()} for m, row in estimates.items()}
    pairs = {}
    for s in z:
        for ref in ("original", "A-128", "B-128"):
            if s == ref:
                continue
            a, b = estimates[s], estimates[ref]
            pairs[s + "_vs_" + ref] = {
                k: ci(v.astype(float) - b[k]) for k, v in a.items() if k in b
            }
    print(
        fold,
        arm,
        [
            (k, round(v["PDMS"][0], 2), round(v.get("M", [0])[0], 2))
            for k, v in vals.items()
        ],
    )
    return dict(
        source=proof,
        carried=digest(carried),
        frames=len(ids),
        logs=len(set(GROUP[ids])),
        keys=[91, 137],
        scores=vals,
        pairs=pairs,
        switch={k: ci(v != original) for k, v in z.items()},
    )


def main(root, arms):
    out = {
        arm: [audit(root / name, arm) for name in ("pools", "repeat")] for arm in arms
    }
    (root / "separate.json").write_text(
        json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arms", nargs="+")
    main(**vars(p.parse_args()))
