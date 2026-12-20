"""Measure the magnitude of request failures without redefining the primary outcome."""

import json
import argparse
from pathlib import Path
import numpy as np
from analyze_pools import SUP, GROUP
from contrasts import digest, intervals
from retention_drift import NAMES


def features(x):
    d = np.linalg.norm(x[..., -1, :2] - x[..., 0, :2], axis=-1)
    angle = np.rad2deg(x[..., 2].mean(-1))
    lengths = np.linalg.norm(
        np.diff(x[..., :2], axis=-2, prepend=np.zeros_like(x[..., :1, :2])), axis=-1
    )
    trend = lengths[..., 4:].mean(-1) - lengths[..., :4].mean(-1)
    lab = np.select(
        [
            d < 5,
            angle > 13,
            angle > 4.5,
            angle < -13,
            angle < -4.5,
            trend > 0.25,
            trend < -0.25,
        ],
        [0, 5, 4, 7, 6, 2, 3],
        default=1,
    )
    return d, angle, trend, lab


def describe(d, a, t, delta):
    # Distance and motion increments in meters, mean heading in degrees.
    # Diagnostic tolerance units, not sensor error or an alternate safety definition.
    total = np.stack(
        [
            (d - 5),
            np.maximum.reduce([5 - d, np.abs(a) - 4.5, (np.abs(t) - 0.25) * 20]),
            np.maximum.reduce([5 - d, np.abs(a) - 4.5, (0.25 - t) * 20]),
            np.maximum.reduce([5 - d, np.abs(a) - 4.5, (0.25 + t) * 20]),
            np.maximum.reduce([5 - d, 4.5 - a, a - 13]),
            np.maximum(5 - d, 13 - a),
            np.maximum.reduce([5 - d, 4.5 + a, -a - 13]),
            np.maximum(5 - d, 13 + a),
        ],
        axis=-1,
    )
    return total <= delta


def unpack(record, turn):
    mask = record["turn"] == turn
    ids = record["ids"][mask]
    x = record["x"][mask].reshape(-1, 2, 8, 8, 3)
    f = record["f"][mask].reshape(-1, 2, 8).astype(bool)
    d, a, t, y = features(x)
    np.testing.assert_array_equal(y, record["y"][mask].reshape(-1, 2, 8))
    return ids, x, f, d, a, t, y


def contrast(first, last, turn):
    ids, x0, f0, d0, a0, t0, y0 = unpack(first, turn)
    ix, x1, f1, d1, a1, t1, y1 = unpack(last, turn)
    np.testing.assert_array_equal(ids, ix)
    assert len(ids) == (64 if turn else 256)
    supp = SUP[ids].astype(bool)
    z = np.arange(8)
    start = (y0 == z) & f0 & supp[:, None, :]
    final = (y1 == z) & f1 & supp[:, None, :]
    lost = start & f1 & (y1 != z)
    drift_dist = np.linalg.norm(x1[..., -1, :2] - x0[..., -1, :2], axis=-1)
    diag = {}
    for scale in [0.5, 1.0, 2.0]:
        # Each request has its own allowed range. The class labels need not be exhaustive for this sensitivity analysis.
        approx = np.diagonal(describe(d1, a1, t1, scale), axis1=-2, axis2=-1)
        assert np.all(approx[final])
        attr = lost & ~approx
        count = lost.sum()
        diag[str(scale)] = dict(
            outside=int(attr.sum()),
            raw=int(count),
            fraction=float(attr.sum() / max(int(count), 1)),
        )
    eligible = supp.sum(1) >= 2
    ci, _ = intervals(GROUP[ids][eligible])

    def stable(hit):
        n = hit.all(1)[eligible].sum(1)
        den = supp[eligible].sum(1)
        return n * (n - 1) / (den * (den - 1))

    normal = stable(start)
    # Re-credit only near misses of the endpoint, leaving the SFT metric strict.
    softened = stable(
        np.diagonal(describe(d0, a0, t0, 1.0), axis1=-2, axis2=-1)
        & f0
        & supp[:, None, :]
    )
    generous = stable(
        (np.diagonal(describe(d1, a1, t1, 1.0), axis1=-2, axis2=-1))
        & f1
        & supp[:, None, :]
    )
    for k, name in enumerate(NAMES):
        m = lost[:, :, k]
        if not m.any():
            continue

        def stats(v):
            return np.quantile(v[..., k][m], [0.25, 0.5, 0.75]).tolist()

        diag[name] = dict(
            new_miss_count=int(m.sum()),
            old_d=stats(d0),
            new_d=stats(d1),
            delta_d=stats(d1 - d0),
            old_yaw=stats(a0),
            new_yaw=stats(a1),
            delta_yaw=stats(a1 - a0),
            old_trend=stats(t0),
            new_trend=stats(t1),
            delta_trend=stats(t1 - t0),
            displacement=stats(drift_dist),
            above_2m=int((m & (drift_dist[..., k] > 2)).sum()),
        )
    return dict(
        raw=int(lost.sum()),
        over2m=int((lost & (drift_dist > 2)).sum()),
        initial=ci(normal),
        final=ci(stable(final)),
        soft_start=ci(softened),
        soft_gap=ci(generous - softened),
        generous=ci(generous),
        generous_gap=ci(generous - normal),
        measures=diag,
    )


def run(root):
    base = root / "motion"
    out = {}
    with np.load(base / "D0-0.npz") as start:
        for path in sorted(base.glob("*.npz")):
            if path.stem == "D0-0":
                continue
            with np.load(path) as last:
                natural, turn = [contrast(start, last, t) for t in [0, 1]]
                out[path.stem] = dict(
                    natural=natural,
                    turn=turn,
                    source=digest(base / "D0-0.npz"),
                    target=digest(path),
                    replays=int(last["s"].shape[0] * 16),
                    error=max(float(start["err"]), float(last["err"])),
                )
                print(
                    path.stem,
                    natural["raw"],
                    natural["over2m"],
                    np.round(natural["generous_gap"], 2),
                )
                for key in ("stop_slow", "cruise"):
                    v = natural["measures"].get(key)
                    if v:
                        print(
                            key,
                            v["new_miss_count"],
                            np.round(
                                [
                                    v["old_d"][1],
                                    v["new_d"][1],
                                    v["displacement"][1],
                                    v["above_2m"],
                                ],
                                2,
                            ),
                        )
    (root / "motion.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
