"""Decision-time inputs and disjoint driving-session splits for the feedback experiment."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import numpy as np

TASK = Path(__file__).resolve().parents[1]
BANK = TASK / "inputs/candidate-bank"
OUT = TASK / "results" / os.environ.get("FEEDBACK_RUN", "feedback")
FEATURES = TASK / "results/features/scene_features.sqlite3"
PHRASES = (
    "accelerat", "decelerat", "slow", "stop", "maintain", "yield", "brak", "wait",
    "turn", "straight", "lane change", "left", "right", "pedestrian", "vehicle",
    "intersection", "traffic light", "cross", "park", "follow", "clear", "stationary",
)


def context_features(record):
    history = record["history_2hz"]
    motion_fields = ("x_forward", "y_left", "yaw_relative", "velocity_x",
                     "velocity_y", "acceleration_x", "acceleration_y")
    motion = [frame[key] for frame in history for key in motion_fields]
    words = record["reasoning"].lower()
    semantic = [float(phrase in words) for phrase in PHRASES]
    return np.asarray([*record["navigation_onehot"], *motion,
                       *semantic, min(len(words), 2000) / 100], dtype=np.float32)


@dataclass
class Bank:
    token: np.ndarray
    session: np.ndarray
    context: np.ndarray
    plan: np.ndarray
    score: np.ndarray
    geometry: np.ndarray | None = None

    def take(self, index):
        return Bank(self.token[index], self.session[index], self.context[index],
                    self.plan[index], self.score[index],
                    None if self.geometry is None else self.geometry[index])

    def __len__(self):
        return len(self.token)


def load_archive(split):
    def shard_arrays():
        paths = sorted((BANK / "candidates" / split).glob("*.npz"))
        for p in paths:
            with np.load(p) as x, np.load(BANK / "scores" / split / p.name) as y:
                if not np.array_equal(x["token"], y["token"]) or x["heads"].tolist() != [b"il", b"rl"]:
                    raise ValueError(f"Candidate/feedback identity mismatch at {p}")
                yield x["token"], x["trajectory"], y["score"]

    token, plan, score = (np.concatenate(field) for field in zip(*shard_arrays()))
    positions = {t.decode(): i for i, t in enumerate(token)}
    sessions = np.zeros(len(token), dtype="S48")
    context = None
    with sqlite3.connect(f"file:{FEATURES}?mode=ro", uri=True) as db:
        for tok, session, payload in db.execute(
                "SELECT token,session,feature_json FROM features WHERE split=?", (split,)):
            pos = positions[tok]
            row = context_features(json.loads(payload))
            if context is None:
                context = np.empty((len(token), len(row)), dtype=np.float32)
            sessions[pos] = session.encode()
            context[pos] = row
    if len(positions) != len(token) or np.any(sessions == b"") or not np.isfinite(context).all():
        raise ValueError("Incomplete scene join")
    if not np.all((score >= 0) & (score <= 1)):
        raise ValueError("Expected scores on the original 0 to 1 scale")
    return Bank(token, sessions, context, plan, score * 100.0)


def session_roles(sessions):
    prefix = b"icml27-paired-field-20261130-v1:"
    ordered = sorted(set(sessions), key=lambda s: hashlib.sha256(prefix + s).digest())
    roles = ["proxy", "moments", "acquisition", "acquisition"]
    mapping = {name: roles[i % len(roles)] for i, name in enumerate(ordered)}
    return np.array([mapping[s] for s in sessions])


def save_arrays(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp, path)


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def physical_features(plan):
    """Eight future poses from a VLA, with speed/curvature summaries available before simulation."""
    pos = plan[..., :2]
    delta = np.diff(pos, axis=-2, prepend=np.zeros_like(pos[..., :1, :]))
    step = np.linalg.norm(delta, axis=-1)
    speed = step * 2
    acceleration = 2 * np.diff(speed, axis=-1)
    heading = plan[..., 2]
    summary = np.stack((step.sum(-1), acceleration.min(-1), acceleration.max(-1),
                        np.abs(np.diff(acceleration, axis=-1)).max(-1),
                        np.abs(heading).max(-1), np.max(np.abs(pos[..., 1]), axis=-1)), axis=-1)
    return np.concatenate((plan.reshape(*plan.shape[:-2], -1), speed, summary), axis=-1)


def join_context(context, local):
    shape = (len(context),) + (1,) * (local.ndim - 2) + (context.shape[-1],)
    repeated = np.broadcast_to(context.reshape(shape), (*local.shape[:-1], context.shape[-1]))
    return np.concatenate((local, repeated), axis=-1)


def point_inputs(context, plan):
    return join_context(context, physical_features(plan))


def edges(context, plan, proxy, factor_rms):
    """Symmetric cross-policy features. Both predicted trajectory pools are available offboard."""
    a, b = plan[:, 0, :, None], plan[:, 1, None, :]
    diff = a - b
    xy = np.linalg.norm(diff[..., :2], axis=-1)
    angle = np.abs(np.arctan2(np.sin(diff[..., 2]), np.cos(diff[..., 2])))
    pa, pb = proxy[:, 0, :, None], proxy[:, 1, None, :]
    sa, sb = factor_rms[:, 0, :, None], factor_rms[:, 1, None, :]
    mid = ((a + b) * 0.5)[..., [1, 3, 5, 7], :]
    mid = mid.reshape(*xy.shape[:-1], -1)
    extra = np.stack(((pa+pb)/2, np.abs(pa-pb), (sa+sb)/2, np.abs(sa-sb)), axis=-1)
    data = np.concatenate((xy, angle, np.abs(diff[..., [1, 3, 5, 7], 0]),
                           np.abs(diff[..., [1, 3, 5, 7], 1]), mid, extra), axis=-1)
    return join_context(context, data), xy.mean(axis=-1)
