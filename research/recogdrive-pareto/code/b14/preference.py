"""Pairwise pilot reward from blinded votes (AI proxy in C2). No rule labels, no test inputs."""

import numpy as np
import json, sys
from pathlib import Path
from collections import Counter

VERSION = "IL1213-TRACK-01"
COLUMNS = [
    "progress_m",
    "speed_change",
    "rms_accel",
    "rms_jerk",
    "peak_abs_yaw_rate",
    "lateral_travel",
]


def features(poses):
    """PDM-tracked local poses at t=0.5,...,4 seconds. No access to score fields."""
    poses = np.asarray(poses, dtype=float)
    assert poses.ndim == 3 and poses.shape[1:] == (8, 3) and np.isfinite(poses).all()
    a = np.concatenate([np.zeros((len(poses), 1, 3)), poses], 1)
    vel = np.diff(a[:, :, :2], axis=1) / 0.5
    speed = np.linalg.norm(vel, axis=-1)
    acc = np.diff(vel, axis=1) / 0.5
    jerk = np.diff(acc, axis=1) / 0.5
    rms = lambda z: np.sqrt((z**2).sum(-1).mean(1))
    return np.stack(
        [
            speed.sum(1) * 0.5,
            speed[:, -1] - speed[:, 0],
            rms(acc),
            rms(jerk),
            np.abs(np.diff(np.unwrap(a[:, :, 2], axis=1), axis=1)).max(1) * 2,
            np.abs(vel[:, :, 1]).sum(1) * 0.5,
        ],
        axis=1,
    )


def votes(index, files, source="human"):
    bykey = {x["key"]: [] for x in index}
    aliases = set()
    counts = Counter()
    for f in files:
        a = json.loads(Path(f).read_text())
        if a.get("source", "human") != source:
            raise ValueError("Human and AI preference data must be handled separately")
        if a.get("version") != VERSION:
            raise ValueError("Wrong stimulus version")
        alias = a["annotator"].strip()
        if not alias or alias in aliases:
            raise ValueError("Use one completed submission per distinct annotator")
        aliases.add(alias)
        for k, v in a["answers"].items():
            if k not in bykey or v not in ("A", "B", "tie", "neither", "abstain"):
                raise ValueError((k, v))
            counts[v] += 1
            bykey[k].append(v)
    if not aliases:
        raise ValueError("Human votes are required")
    return bykey, dict(source=source, annotators=len(aliases), counts=dict(counts))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -32.0, 32.0)))


def solve(x, y, reg=2.0):
    # Bernoulli pairwise likelihood on utility DIFFERENCES, no position intercept.
    w = np.zeros(x.shape[1])
    for _ in range(40):
        p = sigmoid(x @ w)
        g = x.T @ (p - y) + reg * w
        step = np.linalg.solve((x.T * (p * (1 - p))) @ x + reg * np.eye(len(w)), g)
        w -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return w


def fit(tracked, index, files, source="human"):
    answers, meta = votes(index, files, source)
    assert len(set(r["session"] for r in index)) == len(index)
    bysplit = {"fit": [], "holdout": []}
    agreement = []
    for row in index:
        v = answers[row["key"]]
        y = [dict(A=1.0, B=0.0, tie=0.5)[z] for z in v if z in ("A", "B", "tie")]
        if not y:
            continue
        if len(y) > 1:
            agreement.append(float(len(set(y)) == 1))
        a, b = features(np.asarray(tracked[row["token"]])[row["order"]])
        bysplit[row["split"]].append((a - b, np.mean(y)))
    if min(map(len, bysplit.values())) < 2:
        raise ValueError("Need paired votes in both splits")
    x, y = map(np.asarray, zip(*bysplit["fit"]))
    xt, yt = map(np.asarray, zip(*bysplit["holdout"]))
    if not np.any(y != 0.5):
        raise ValueError("No directional human preferences to fit")
    scale = np.maximum(np.sqrt((x * x).mean(0)), 0.01)
    w = solve(x / scale, y) / scale
    rng = np.random.default_rng(1213)
    boots = []
    for _ in range(128):
        ids = rng.integers(len(x), size=len(x))
        boots.append((solve(x[ids] / scale, y[ids]) / scale).tolist())
    val = sigmoid(xt @ w)
    direction = yt != 0.5
    meta.update(
        fit=len(y),
        holdout=len(yt),
        directional_holdout=int(direction.sum()),
        multi_rater_unanimity=float(np.mean(agreement)) if agreement else None,
        heldout_logloss=float(-np.mean(yt * np.log(val) + (1 - yt) * np.log1p(-val))),
        heldout_direction_accuracy=float(
            np.mean((val[direction] > 0.5) == (yt[direction] > 0.5))
        )
        if direction.any()
        else None,
    )
    return dict(
        version=VERSION,
        columns=COLUMNS,
        coefficients=w.tolist(),
        ensemble=boots,
        metrics=meta,
    )


def adjustment(poses, eligible, front, advantage, model):
    """Proposed bounded GRPO auxiliary. No new positive advantage for dominated/unsafe candidates."""
    assert model["version"] == VERSION and model["columns"] == COLUMNS
    out = np.array(advantage, dtype=np.float64, copy=True)
    ok = np.asarray(eligible, bool)
    if ok.sum() < 2:
        return out
    u = features(poses)[ok] @ np.asarray(model["ensemble"]).T
    rel = u - u.mean(axis=0)
    confident = (np.mean(rel > 0, axis=1) >= 0.90) | (np.mean(rel < 0, axis=1) >= 0.90)
    out[ok] += 0.10 * np.tanh(rel.mean(1)) * confident
    mask = ok & ~np.asarray(front, bool)
    out[mask] = np.minimum(out[mask], 0.0)
    return out
