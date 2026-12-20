"""Within-request transitions on the very same witnessed pair and noise."""

import argparse
import json
import numpy as np
from pathlib import Path
from analyze_pools import P1, SUP, GROUP
from contrasts import intervals

NAMES = (
    "stop_slow",
    "cruise",
    "accelerate",
    "decelerate",
    "left_change",
    "left_turn",
    "right_change",
    "right_turn",
)
STATUS = ("pass_and_match", "pass_but_drift", "fails_only", "fails_and_drifts")


def table(path, turn):
    with np.load(path / "private.npz") as p:
        sel = np.where((p["turn"] == turn) & (p["fold"] == 2))[0]
        sel = sel[np.argsort(p["row"][sel])]
        ids = p["row"][sel]
        y = p["y"][sel, :16].reshape(-1, 2, 8)
        s = p["score"][sel, :16].reshape(-1, 2, 8, 7)
        f = p["F"][sel, :16].reshape(-1, 2, 8).astype(bool)
        np.testing.assert_array_equal(f, (s[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1))
        bad = y != np.arange(8)
        k = bad.any(1).astype(int) + 2 * (~f).any(1).astype(int)
        return ids, y, s, f, k


def joint_status(k, pairs):
    # Combine two binary flags for both classes and both independent keys.
    i, j = pairs
    return k[:, i] | k[:, j]


def analyze(old, new, turn, expect):
    ids, before, score0, f0, k0 = old
    ix, after, score1, f1, k1 = new
    np.testing.assert_array_equal(ids, ix)
    req = SUP[ids].astype(bool)
    i, j = np.triu_indices(8, 1)
    valid = req[:, i] & req[:, j]
    use = valid.any(1)
    den = valid[use].sum(1)
    left = joint_status(k0, (i, j))[use]
    right = joint_status(k1, (i, j))[use]
    panel = valid[use]
    ci, means = intervals(GROUP[ids][use])

    def share(x):
        return (panel & x).sum(1) / den

    joint = np.array(
        [
            [means(share((left == m) & (right == n))).mean() for n in range(4)]
            for m in range(4)
        ]
    )
    assert abs(joint.sum() - 100) < 1e-7
    c = expect["estimate"]
    np.testing.assert_allclose(joint[0].sum(), c["D0-0"]["stats"]["stable"][0])
    out = dict(
        eligible=int(use.sum()),
        turn=turn,
        joint=joint.tolist(),
        lost_drift=ci(share((left == 0) & (right == 1))),
        lost_fails=ci(share((left == 0) & (right >= 2))),
        recovered=ci(share((left > 0) & (right == 0))),
        net=ci(share(right == 0) - share(left == 0)),
    )
    assert (
        abs(
            out["net"][0]
            + out["lost_drift"][0]
            + out["lost_fails"][0]
            - out["recovered"][0]
        )
        < 1e-7
    )
    per = {}
    for z, name in enumerate(NAMES):
        mask = req[:, z]
        if not mask.any():
            continue
        gc, _ = intervals(GROUP[ids][mask])
        prior = f0[mask, :, z] & (before[mask, :, z] == z)
        later = f1[mask, :, z] & (after[mask, :, z] == z)
        lost = prior & ~later
        transition = after[mask, :, z][lost & f1[mask, :, z]]
        lost_to = np.bincount(transition.astype(int), minlength=8)
        assert lost_to[z] == 0
        per[name] = dict(
            n=int(mask.sum()),
            logs=len(np.unique(GROUP[ids][mask])),
            initial=gc(prior),
            later=gc(later),
            delta=gc(later.astype(float) - prior),
            lost_but_f=gc(lost & f1[mask, :, z]),
            lost_fails=gc(lost & ~f1[mask, :, z]),
            recovered=gc(~prior & later),
            pdms=gc(score1[mask, :, z, 0] - score0[mask, :, z, 0]),
            progress=gc(score1[mask, :, z, 3] - score0[mask, :, z, 3]),
            raw_newly_wrong_but_f=lost_to.tolist(),
        )
    out["class"] = per
    return out


def run(root):
    reports = json.loads((root / "controls.json").read_text())
    result = []
    for turn in [0, 1]:
        q = reports[turn]
        origin = table(P1 / "curves/50/D0-19", turn)
        records = {}
        for name in q["changes"]:
            if "stable" not in q["changes"][name]:
                continue
            d = analyze(origin, table(root / "pools" / name, turn), turn, q)
            np.testing.assert_allclose(
                d["net"], q["changes"][name]["stable"], atol=1e-10
            )
            records[name] = d
            if turn == 0:
                print(
                    name,
                    {
                        k: round(d[k][0], 2)
                        for k in ["lost_drift", "lost_fails", "recovered", "net"]
                    },
                )
                if name.endswith("128"):
                    print(
                        [
                            (k, round(v["delta"][0], 1), v["n"])
                            for k, v in d["class"].items()
                        ]
                    )
        result.append(records)
    (root / "drift.json").write_text(
        json.dumps(
            dict(status=STATUS, labels=NAMES, records=result), indent=2, allow_nan=False
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
