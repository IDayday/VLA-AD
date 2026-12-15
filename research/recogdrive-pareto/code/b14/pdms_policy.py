"""Train-only noise selection and score-constrained preference comparisons."""

import numpy as np, json
from pathlib import Path
import preference


def choose(path):
    # Only training scenes, no navtest. Maximize typical quality while retaining a broad tail.
    q = json.load(open(path))
    assert q["status"] == "COMPLETE" and q["scenes"] == 512
    b = q["arms"]["0.04+0"]["mean"]
    arms = []
    for key, d in q["arms"].items():
        low, n = key.split("+")
        if int(n) == 0:
            continue
        a = d["mean"]
        if (
            a["best"] >= b["best"] - 0.20
            and a["tracked_ade"] >= b["tracked_ade"] * 0.5
            and a["valid"] >= b["valid"]
        ):
            arms.append((a["mean"], float(low), int(n)))
    if arms:
        _, low, n = max(arms)
        return dict(low=low, wide=n, qualified=True)
    return dict(low=0.02, wide=8, qualified=False)


def comparisons(poses, scores, eligible, front, adv, ens):
    """Transfer limited advantage only where preference and PDMS do not disagree."""
    out = np.asarray(adv, dtype=np.float64).copy()
    ids = np.flatnonzero(eligible)
    if len(ids) < 2 or not front[ids].any():
        return out
    z = preference.features(poses)[ids]
    u = z @ ens.T
    distance = z[:, 0]
    gap = np.abs(distance[:, None] - distance[None, :])
    pdms = scores[ids, 0]
    ep = scores[ids, 3]
    allowed = (
        (gap <= 1.0)
        & (np.abs(ep[:, None] - ep[None, :]) <= 0.02)
        & (pdms[:, None] >= pdms[None, :] - 1e-7)
    )
    allowed &= front[ids, None]
    allowed &= pdms[:, None] >= pdms.max() - 0.02
    if not allowed.any():
        return out
    diff = u[:, None, :] - u[None, :, :]
    conf = np.mean(diff > 0, axis=2) >= 0.90
    benefit = np.where(allowed & conf, np.tanh(diff.mean(2)), 0.0)
    benefit = np.maximum(benefit, 0)
    shifts = benefit.sum(1) - benefit.sum(0)
    shifts *= 0.12 / max(1.0, abs(shifts).max())
    out[ids] += shifts
    assert (
        abs(out.sum() - np.sum(adv, dtype=np.float64)) < 1.0e-6
        and np.max(abs(out - adv)) <= 0.120001
    )
    assert np.all(out[~front] <= np.asarray(adv)[~front] + 1e-7)
    return out


if __name__ == "__main__":
    o = Path("outputs")
    rm = np.array(json.load(open(o / "ai01/reward_ai.json"))["ensemble"])
    ignore = {
        x["session"] for x in json.load(open(o / "blind-tracked01/index.private.json"))
    }
    tracked = {
        r["token"]: r["plans"]
        for r in map(json.loads, open(o / "tracked01/tracked.jsonl"))
    }
    vals = []
    for f in sorted((o / "bank02").glob("rollout-*.jsonl")):
        for d in map(json.loads, f.open()):
            if d["log"].rsplit("_", 2)[0] in ignore:
                continue
            score = np.array(d["scores"])
            ok = np.array(d["progress_mask"]) & (score[:, 4] == 1) & (score[:, 6] == 1)
            delta = comparisons(
                tracked[d["token"]], score, ok, np.array(d["front"]), np.zeros(16), rm
            )
            vals.append(
                [
                    int(np.any(abs(delta) > 1e-7)),
                    int((abs(delta) > 1.0e-7).sum()),
                    abs(delta).max(),
                    delta @ score[:, 0],
                ]
            )
    vals = np.array(vals)
    assert len(vals) == 1428 and vals[:, 3].min() > -1.0e-6 and vals[:, 0].sum() > 0
    print(
        "train groups",
        len(vals),
        "active, adjusted, peak and dot",
        vals.sum(0),
        vals.max(0),
    )
