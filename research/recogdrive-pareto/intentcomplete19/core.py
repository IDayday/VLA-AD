"""Immutable source access and trajectory operations. All data remain in private storage."""

import numpy as np
import sys, os, time, io, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
L = Path(os.getenv("LABEL_ROOT", BASE / "labels8_19/private"))
D = Path(os.environ["DRIVESTA_ROOT"] if "DRIVESTA_ROOT" in os.environ else os.environ.get("D", "."))
W = HERE / "private"
W.mkdir(mode=0o700, exist_ok=True)
N = 103288


def mem(k):
    return np.load(L / (k + ".npy"), mmap_mode="r", allow_pickle=False)


def raw(f):
    for j in range(5):
        try:
            return f.read_bytes()
        except OSError:
            if j == 4:
                raise
            time.sleep(0.35 * (1 + j))


def packed(p, **kw):
    tmp = p.with_suffix(".partial")
    with tmp.open("wb") as fd:
        np.savez_compressed(fd, **kw)
    tmp.replace(p)


def textfile(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda v: v.item()) + "\n")
    tmp.replace(p)


def pace(p):
    a = p.astype("f8")
    steps = np.linalg.norm(np.diff(a[:, :, :2], axis=1, prepend=0.0), axis=2)
    delta = steps[:, 4:].mean(1) - steps[:, :4].mean(1)
    return np.select(
        [np.linalg.norm(a[:, -1, :2] - a[:, 0, :2], axis=-1) < 5, delta > 0.25, delta < -0.25],
        [0, 2, 3],
        default=1,
    ).astype("i1")


def out_back(p):
    y = np.abs(p[:, :, 1])
    end = y[:, -2:].max(1)
    peak = y[:, :-2].max(1)
    return (end <= 0.6) & (peak >= 1) & ((peak - end) >= 0.8) & (np.abs(p[:, -1, 2]) <= np.deg2rad(12))


def separated(p, tol=0.25):
    if len(p) < 2:
        return False
    xy = p[:, :, :2].astype(float)
    a = np.ptp(xy, axis=0)
    if a.max() >= tol:
        return True
    if np.max(np.linalg.norm(a, axis=-1)) < tol:
        return False
    for i in range(1, len(xy)):
        if np.max(np.sum((xy[:i] - xy[i]) ** 2, axis=2)) >= tol * tol:
            return True
    return False


def valid(p, v):
    # 2 Hz proposal constraints from gridnext18/propose.valid
    u = np.diff(p[:, :, :2], axis=1, prepend=0.0) * 2
    h = p[:, :, 2]
    speed = np.linalg.norm(u, axis=2)
    acc = np.diff(speed, axis=1, prepend=float(v)) * 2
    turn = ((np.diff(h, axis=1, prepend=0.0) + np.pi) % (2 * np.pi) - np.pi) * 2
    front = (u * np.stack([np.cos(h), np.sin(h)], 2)).sum(2)
    return (
        (front >= -0.002)
        & (speed <= 25)
        & (acc >= -6)
        & (acc <= 4.5)
        & (abs(turn) <= 1)
        & (abs(turn * speed) <= 4.5)
        & (abs(turn) * 3.089 < np.maximum(speed, 0.4) * np.tan(0.7))
    ).all(1) & (abs(np.diff(acc, axis=1) * 2) <= 14).all(1)


def raw_sta(i, paths):
    t, rel, slot = paths[i]
    a = np.load(io.BytesIO(raw(D / rel / "candidates.npy")), allow_pickle=False)
    return a["trajectories"], a["labels"], np.array(slot, "i4")


def fpass(s):
    # DriveSTA file order: NC DAC EP TTC Comfort DDC PDMS
    return (s[:, [0, 1, 3, 4, 5]] >= 0.999999).all(axis=1)


def safe(s):
    return (s[:, [0, 1, 3]] >= 0.999999).all(axis=1)


def load_sta():
    arr = json.loads(raw(BASE / "gridstart18/snapshot/gridready18/sta.json"))
    tokens = mem("tokens")
    assert len(arr) == N and tokens.tolist() == [t[0] for t in arr]
    return arr


def groups(i):
    lo, hi = off[i : i + 2]
    return keys[lo:hi]


def existing(i):
    g = groups(i)
    return g[(mapid[g] >= 0) & (mask[g] == 0)]


def inputs():
    global keys, off, mask, mapid
    keys, off, mask, mapid = map(mem, ["group", "offset", "mask", "v2"])
