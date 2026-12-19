"""Fixed witness sets, alternative execution thresholds, and within-class deduplication."""
import os, json, time, pickle, lzma, sys
import numpy as np
import multiprocessing as mp
from pathlib import Path
from score_curve import replay, root, group, support, rows, report, mean
from cache8 import _relative
from maneuvers import classify, increments
import tracking19 as tr
from navsim.evaluate.pdm_score_batch import (
    _trajectory_arrays_to_state_array_interpolated_exact as fast,
    get_trajectory_as_array,
)


def relabel(x, scale):
    steps = np.linalg.norm(increments(x), axis=-1)
    d = np.linalg.norm(x[:, -1, :2] - x[:, 0, :2], axis=-1)
    yaw = np.rad2deg(x[:, :, 2].mean(1))
    delta = steps[:, 4:].mean(1) - steps[:, :4].mean(1)
    return np.select(
        [
            d < 5 * scale,
            yaw > 13 * scale,
            yaw > 4.5 * scale,
            yaw < -13 * scale,
            yaw < -4.5 * scale,
            delta > 0.25 * scale,
            delta < -0.25 * scale,
        ],
        [0, 5, 4, 7, 6, 2, 3],
        1,
    )


def unique(y, ok, x, thr):
    # Keep first feasible representative unless every earlier same-class representative
    # is at least thr metres away at one or more of the eight synchronized poses.
    distance = np.max(
        np.sum((x[:, None, :, :2] - x[None, :, :, :2]) ** 2, axis=-1), axis=2
    )
    duplicate = (distance < thr**2) & (y[:, None] == y[None, :])
    kept = np.zeros(len(y), bool)
    for j in np.flatnonzero(ok):
        kept[j] = not (duplicate[j] & kept).any()
    return np.cumsum(kept)[[0, 1, 3, 7, 15, 31, 63]]


def one(args):
    i, p, y, f = args
    car = pickle.loads(
        lzma.decompress(replay.retry(lambda: replay.metric(rows[i]).read_bytes()))
    )
    ego = car.ego_state
    o = ego.rear_axle
    pdm = get_trajectory_as_array(car.trajectory, tr.sampling, ego.time_point)
    states = fast(car, p.astype(float), tr.sampling)
    tracks = tr.sim.simulate_proposals(np.concatenate([pdm[None], states]), ego)[
        1:, 5::5, :3
    ]
    x = _relative(tracks, [o.x, o.y, o.heading])
    np.testing.assert_array_equal(classify(x), y)
    np.testing.assert_array_equal(relabel(x, 1.0), y)
    counts = []
    for j in range(17, len(f), 64):
        sl = slice(j, j + 64)
        counts.append(np.stack([unique(y[sl], f[sl], x[sl], r) for r in [0.25, 1.0]]))
    return np.stack(counts), np.stack([relabel(x[:16], r) for r in [0.9, 1, 1.1]])


def run(d, pool):
    dest = d / "sensitivity.json"
    if dest.exists():
        return
    obj = dict(np.load(d / "private.npz"))
    rows_ = obj["row"]
    plans = np.concatenate([np.load(d / f"{j}.npz")["p"] for j in range(16)])
    assert plans.shape[1] in [81, 145]
    valid = obj["F"]
    labels = obj["y"]
    r = pool.map(one, zip(rows_, plans, labels, valid), chunksize=4)
    counts, variants = map(np.stack, zip(*r))
    result = {}
    for fold in [1, 2]:
        for turn in [0, 1]:
            mask = (obj["fold"] == fold) & (obj["turn"] == turn)
            g = group[rows_[mask]]
            f = valid[mask, : 8 * fold].reshape(-1, fold, 8)
            sup = support[rows_[mask]]
            ref = labels[mask, : 8 * fold].reshape(-1, fold, 8)
            rate = {}
            for j, k in enumerate(["0.9", "1.0", "1.1"]):
                y = variants[mask, j, : 8 * fold].reshape(-1, fold, 8)
                ctrl = report(y, f, sup, g)
                rate[k] = dict(
                    change=mean(y != ref, g),
                    pair=ctrl["paired"],
                    hit=ctrl["all_requests"],
                )
            K = {}
            for k in range(counts.shape[1]):
                for j, m in enumerate(["0.25", "1.0"]):
                    K[f"{k}-{m}"] = [mean(counts[mask, k, j, c], g) for c in range(7)]
            result[f"{fold}-{turn}"] = dict(threshold=rate, distinct=K)
    dest.write_text(json.dumps(result, allow_nan=False))
    print(d.parent.name, d.name, "done", flush=True)


if __name__ == "__main__":
    with mp.get_context("fork").Pool(12, initializer=tr.init) as pool:
        for d in sys.argv[1:]:
            run(Path(d), pool)
