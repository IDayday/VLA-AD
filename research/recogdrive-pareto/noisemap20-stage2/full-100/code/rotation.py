"""Audit thresholded coverage under the native mixture and fixed request counts."""
import numpy as np
import argparse, os, hashlib
from pathlib import Path
from primary import raw, root, read, save, group, delta, intervals


def seed(token):
    return np.random.default_rng(
        int.from_bytes(
            hashlib.sha256(f"route-18-{token}".encode()).digest()[:8], "little"
        )
    )


def analyze(dest, name, a, b):
    base = (Path(os.environ["QROOT"]) if name == "High" else root) / "curves"
    run = ("D0" if name == "High" else name) + "-19"
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    sets = [raw(base / str(e) / run) for e in [a, b]]
    for field in ["row", "fold", "turn"]:
        np.testing.assert_array_equal(sets[0][field], sets[1][field])
    out = dict(arm=name, epochs=[a, b])
    for key, turn in [("natural", 0), ("turn", 1)]:
        sel = (sets[0]["fold"] == 2) & (sets[0]["turn"] == turn)
        ids = sets[0]["row"][sel]
        g = group[ids]
        assert len(ids) == (64 if turn else 256)

        def bylog(v):
            return {int(k): float(v[g == k].mean()) for k in np.unique(g)}

        def summarize(q):
            return intervals({k: bylog(v) for k, v in q.items()})

        def get(data, rot):
            sl = slice(81, 145) if rot else slice(17, 81)
            s = data["score"][sel, sl]
            f = data["F"][sel, sl].astype(bool)
            y = data["y"][sel, sl]
            assert y.shape == (len(ids), 64) and np.all((y >= 0) & (y < 8))
            np.testing.assert_array_equal(
                f, (s[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
            )
            vals = s[..., 0]
            np.testing.assert_allclose(vals[f], (7 + 5 * s[..., 3][f]) / 12, atol=1e-6)
            alive = np.eye(8, dtype=bool)[y] & f[..., None]
            pass90 = f & (vals >= 0.9)
            high = (alive & pass90[..., None]).any(1)
            present = alive.any(1)
            q = dict(
                F=f.mean(1),
                R=(f * vals).mean(1),
                FP=(f * s[..., 3]).mean(1),
                classes=present.sum(1),
                classes80=(alive & (vals >= 0.8)[..., None]).any(1).sum(1),
                classes90=high.sum(1),
                fraction90=pass90.mean(1),
                any90=pass90.any(1),
                two90=high.sum(1) >= 2,
                passes_below90=(f & ~pass90).mean(1),
            )
            if name != "B":
                if rot:
                    z = np.tile(np.arange(8), (len(ids), 8))
                else:
                    z = np.stack(
                        [
                            seed(tokens[i]).choice(8, size=64, p=p / p.sum())
                            for i, p in zip(ids, data["pi"][sel])
                        ]
                    )
                match = y == z
                q.update(
                    hitF=(f & match).mean(1),
                    hit90=(pass90 & match).mean(1),
                    matched_classes90=(alive & (pass90 & match)[..., None])
                    .any(1)
                    .sum(1),
                    unique_requests=np.eye(8, dtype=bool)[z].any(1).sum(1),
                )
            return q, high, present

        out[key] = dict(logs=len(set(g)), frames=len(ids))
        metrics = []
        for rot in [0] if name == "B" else [0, 1]:
            (old, u, last), (now, v, current) = [get(c, rot) for c in sets]
            lost = u & ~v
            added = v & ~u
            assert np.array_equal(
                now["classes90"] - old["classes90"], added.sum(1) - lost.sum(1)
            )
            d = {k: now[k].astype(float) - old[k] for k in old}
            change = dict(
                added=added.sum(1),
                lost=lost.sum(1),
                still_feasible=(lost & current).sum(1),
                no_longer_feasible=(lost & ~current).sum(1),
                stable=(u & v).sum(1),
            )
            which = "rotation" if rot else "native"
            per_class = [
                summarize(
                    dict(old=u[:, i], new=v[:, i], lost=lost[:, i], gained=added[:, i])
                )
                for i in range(8)
            ]
            out[key][which] = dict(
                old=summarize(old),
                new=summarize(now),
                change=summarize(d),
                turnover=summarize(change),
                by_execution=per_class,
            )
            metrics.append(d)
        if len(metrics) == 2:
            out[key]["rotation_change_minus_native_change"] = summarize(
                {k: metrics[1][k] - metrics[0][k] for k in metrics[0]}
            )
    save(dest, "rotation-" + name, out)
    for k in ("native", "rotation"):
        if k in out["natural"]:
            row = out["natural"][k]
            print(
                name,
                k,
                *[
                    [round(r[h], 4) for h in ["estimate", "low", "high"]]
                    for r in [
                        row["old"]["classes90"],
                        row["new"]["classes90"],
                        row["change"]["classes90"],
                    ]
                ],
                "shift F,high",
                *[round(row["change"][x]["estimate"], 4) for x in ["F", "fraction90"]],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("first", type=int)
    p.add_argument("last", type=int)
    p.add_argument("arms", nargs="+")
    a = p.parse_args()
    for n in a.arms:
        analyze(a.dest, n, a.first, a.last)
