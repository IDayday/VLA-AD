"""Replay the original V1 polygon path and calibrate boundary flags on training logs only."""

from pathlib import Path
import argparse
import json
import multiprocessing as mp
import os
import lzma
import numpy as np
import score_curve as sc
from export_bridge import file_sha

ROOT = Path(os.environ["P1"])
LABELS = ("distance", "turn_limit", "lane_limit", "step_change")


def geometry(t):
    a = t.astype(float)
    assert a.shape[-2:] == (8, 3)
    step = np.linalg.norm(
        np.diff(a[..., :2], axis=-2, prepend=np.zeros((*a.shape[:-2], 1, 2))), axis=-1
    )
    d = np.linalg.norm(a[..., -1, :2] - a[..., 0, :2], axis=-1)
    yaw = np.rad2deg(a[..., 2].mean(-1))
    trend = step[..., 4:].mean(-1) - step[..., :4].mean(-1)
    label = np.select(
        [
            d < 5,
            yaw > 13,
            yaw > 4.5,
            yaw < -13,
            yaw < -4.5,
            trend > 0.25,
            trend < -0.25,
        ],
        [0, 5, 4, 7, 6, 2, 3],
        default=1,
    )
    return np.stack([d, yaw, trend, a[..., -1, 1], label], -1)


def replay_one(data):
    i, plan = data
    f = sc.replay.retry(lambda: sc.replay.metric(sc.rows[i]).read_bytes())
    s, w, c = sc.replay.sim(lzma.decompress(f), plan, False)
    a = c.ego_state.rear_axle
    track = sc._relative(w, [a.x, a.y, a.heading])
    geo = geometry(track)
    y = sc.classify(track)
    np.testing.assert_array_equal(geo[..., 4], y)
    assert np.isfinite(s).all()
    return np.column_stack([s, sc._passed(s), y]), geo


def replay_original(ids, plans, workers):
    shape = plans.shape
    assert shape[0] == len(ids) and shape[-2:] == (8, 3)
    with mp.get_context("fork").Pool(workers, initializer=sc.replay.init) as p:
        a, b = zip(
            *p.map(replay_one, zip(ids, plans.reshape(len(ids), -1, 8, 3)), chunksize=2)
        )
    return [np.stack(x).reshape(*shape[:-2], n) for x, n in [(a, 9), (b, 5)]]


def margin(geo):
    d, yaw, trend, _, label = np.moveaxis(geo, -1, 0)
    return np.stack(
        (abs(d - 5), abs(abs(yaw) - 13), abs(abs(yaw) - 4.5), abs(abs(trend) - 0.25)),
        -1,
    )


def applicable(geo):
    d, yaw, trend, _, label = np.moveaxis(geo, -1, 0)
    moving = d >= 5
    return np.stack(
        (
            np.ones_like(d, dtype=bool),
            moving & (abs(yaw) > 4.5),
            moving & (abs(yaw) <= 13),
            moving & (abs(yaw) <= 4.5),
        ),
        -1,
    )


def flags(geo, thresholds):
    u = margin(geo)
    active = applicable(geo)
    return ((u <= np.asarray(thresholds)) & active).any(-1)


def widths(folder, dest, workers):
    # The first 24 targets are the three repeated draws of eight distinct requests.
    with np.load(folder / "labels.npz") as a:
        ids = a["row"]
        old = a["score"][:, :24]
    group = np.load(ROOT / "design/group.npy")
    split = np.load(ROOT / "design/split.npy")
    logs = np.unique(group[ids])
    valid = np.random.default_rng(416020).permutation(logs)[: round(len(logs) * 0.2)]
    train = np.flatnonzero(~np.isin(group[ids], valid))
    train = train[np.argsort(ids[train])]
    assert len(train) == 6546 and (split[ids] == 0).all()
    use = np.random.default_rng(205121).choice(train, 2048, replace=False)
    entries = []
    for rank in range(16):
        with np.load(folder / f"train-{rank}.npz") as a:
            entries.append((a["row"], a["plans"][:, :24]))
    observed = np.concatenate([r[0] for r in entries])
    assert len(set(observed)) == len(ids)
    order = np.argsort(observed)[np.argsort(np.argsort(ids))]
    np.testing.assert_array_equal(observed[order], ids)
    p = np.concatenate([r[1] for r in entries])[order[use]]
    lab, geo = replay_original(ids[use], p, workers)
    np.testing.assert_allclose(lab, old[use], atol=1e-6, rtol=0)
    raw = geometry(p)
    d = np.abs(raw - geo)[..., [0, 1, 1, 2]]
    band = np.array([1.0, 1.0, 1.0, 0.10])
    near = (margin(raw) <= band) & applicable(raw)
    keep = []
    details = []
    for k, name in enumerate(LABELS):
        data = d[..., k][near[..., k]]
        assert len(data) >= 25
        stats = np.quantile(data, [0.25, 0.50, 0.75, 0.95])
        keep.append(float(stats[2]))
        details.append(
            dict(
                name=name,
                n=len(data),
                band=float(band[k]),
                q25_50_75_95=stats.tolist(),
                class_changed=float((raw[..., 4] != geo[..., 4])[near[..., k]].mean()),
            )
        )
    report = dict(
        steps=8,
        source=file_sha(folder / "labels.npz"),
        rows=len(use),
        logs=len(set(group[ids[use]])),
        replays=len(use) * 24,
        seed=205121,
        width=keep,
        detail=details,
        code=file_sha(Path(__file__)),
    )
    assert not dest.exists()
    dest.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("width", keep, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("dest", type=Path)
    a.add_argument("--workers", type=int, default=18)
    widths(**vars(a.parse_args()))
