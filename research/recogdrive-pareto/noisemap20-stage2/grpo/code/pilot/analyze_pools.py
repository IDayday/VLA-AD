"""Conditional control and coverage at fixed route, frame, and all noise keys."""

from pathlib import Path
import json
import os
import numpy as np
from contrasts import intervals, digest


P1 = Path(os.environ["P1"])
D = P1 / "design"
SUP = np.load(D / "support.npy")
GROUP = np.load(D / "group.npy")


def part(folder, turn, count=None):
    with np.load(folder / "private.npz") as d:
        sel = np.flatnonzero((d["fold"] == 2) & (d["turn"] == turn))
        sel = sel[np.argsort(d["row"][sel])]
        ids = d["row"][sel]
        y, passed, s, pi = [d[k][sel] for k in ["y", "F", "score", "pi"]]
    assert len(ids) == (count or (64 if turn else 256))
    assert (np.load(D / "split.npy")[ids] == 1).all()
    np.testing.assert_array_equal(passed, (s[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1))
    requested = SUP[ids].astype(bool)
    n = requested.sum(-1)
    use = n >= 2
    den = np.maximum(n * (n - 1), 1)
    cond = y.shape[1] > 81
    assert y.shape[1] == (145 if cond else 81)
    out = {}
    for tag, threshold in [("", 0.0), ("90", 0.9)]:
        hit = (y[:, :16].reshape(-1, 2, 8) == np.arange(8)) & (
            passed[:, :16] & (s[:, :16, 0] >= threshold)
        ).reshape(-1, 2, 8)
        count = (hit & requested[:, None]).sum(-1)
        stable = (hit.all(1) & requested).sum(-1)
        out["pair" + tag] = ((count * (count - 1)) / den[:, None]).mean(1)[use]
        out["stable" + tag] = (stable * (stable - 1) / den)[use]
    record = json.loads((folder / "report.json").read_text())[f"2-{turn}"]["control"][
        "paired"
    ]
    ci, _ = intervals(GROUP[ids][use])
    for m, k in [("pair", "both_correct"), ("stable", "stable_pair")]:
        np.testing.assert_allclose(ci(out[m])[0], 100 * record[k], atol=1.0e-9)
    for name, sl in [("fixed", slice(17, 81)), ("rotation", slice(81, 145))]:
        if name == "rotation" and not cond:
            continue
        yy, f, v = y[:, sl], passed[:, sl], s[:, sl, 0]
        alive = np.eye(8, dtype=bool)[yy] & f[..., None]
        out[name + "_classes"] = alive.any(1).sum(1)
        out[name + "_classes90"] = (alive & (v >= 0.9)[..., None]).any(1).sum(1)
        out[name + "_any90"] = ((v >= 0.9) & f).any(1)
        out[name + "_best_R"] = (v * f).max(1)
        out[name + "_F"] = f.mean(1)
        out[name + "_R"] = (v * f).mean(1)
    if not cond:
        out = {k: v for k, v in out.items() if k.startswith("fixed_")}
    return ids, pi, out


def analyze(root, tags, turn):
    agg = {}
    raw = {}
    deltas = {}
    for tag in tags:
        arm, step = tag.split("-")
        family = "D0" if arm in ("D0", "VR", "replay", "extra") else arm
        origin = P1 / "curves" / "50" / (family + "-19")
        prev = family + "-0"
        for label, d in [(prev, origin), (tag, root / "pools" / tag)]:
            if label in raw:
                continue
            ids, pi, table = part(d, turn)
            raw[label] = (ids, pi, table)
            g = GROUP[ids]
            ok = SUP[ids].sum(1) >= 2
            all_ci = intervals(g)[0]
            pair_ci = intervals(g[ok])[0]

            def report(values):
                return {
                    k: (
                        (
                            np.array((pair_ci if len(v) == ok.sum() else all_ci)(v))
                            / (100 if "_classes" in k else 1.0)
                        ).tolist()
                    )
                    for k, v in values.items()
                }

            a = report(table)
            agg[label] = dict(
                stats=a,
                frames=len(ids),
                eligible=int(ok.sum()),
                sha=digest(d / "private.npz"),
            )
        ids0, p0, x0 = raw[prev]
        ids, pi, table = raw[tag]
        np.testing.assert_array_equal(ids, ids0)
        np.testing.assert_allclose(pi, p0, rtol=1e-5, atol=1e-6)
        change = report({k: v.astype(float) - x0[k] for k, v in table.items()})
        deltas[tag] = change
        if turn == 0 and "stable" in change:
            print(
                tag,
                "pair stable stable90 classes90 fixed F",
                *[
                    round(agg[tag]["stats"][k][0], 3)
                    for k in (
                        "pair",
                        "stable",
                        "stable90",
                        "fixed_classes90",
                        "fixed_F",
                    )
                ],
                "stable difference",
                np.round(change["stable"], 2).tolist(),
            )
    pairs = {}
    for left in tags:
        arm, k = left.split("-")
        for other in ("D0", "A", "B", "extra"):
            right = other + "-" + k
            if right not in raw or other == arm:
                continue
            if arm == "A" or (arm == "B" and other != "A"):
                continue
            if arm == "D0" and other == "extra":
                continue
            if arm == "extra" and other == "replay":
                continue
            ids, _, tab = raw[left]
            ix, _, ref = raw[right]
            np.testing.assert_array_equal(ids, ix)
            pairs[left + "_vs_" + right] = report(
                {m: v.astype(float) - ref[m] for m, v in tab.items() if m in ref}
            )
    return dict(estimate=agg, changes=deltas, pairs=pairs)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    tags = sorted(d.parent.name for d in (args.root / "pools").glob("*/report.json"))
    assert tags
    (args.root / "controls.json").write_text(
        json.dumps(
            [analyze(args.root, tags, t) for t in [0, 1]], allow_nan=False, indent=2
        )
        + "\n"
    )
