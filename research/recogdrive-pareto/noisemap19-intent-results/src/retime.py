"""Reparameterise arc length on one curve. Only its last tangent can be extended."""

import numpy as np


def arcs(p):
    v = np.vstack([np.zeros(3), p])
    v[:, 2] = np.unwrap(v[:, 2])
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v[:, :2], axis=0), axis=1))]
    return length, v


def retime(p, deltas, power=2.0):
    length, v = arcs(p)
    t = (np.arange(1, 9) / 8) ** np.asarray(power).reshape(-1, 1)
    query = length[1:] + np.asarray(deltas).reshape(-1, 1) * t
    query = np.maximum.accumulate(query.clip(0), axis=1)
    out = np.stack([np.interp(query, length, z) for z in v.T], axis=-1)
    angle = v[-1, 2]
    out[:, :, :2] += np.maximum(0, query - length[-1])[..., None] * np.array(
        [np.cos(angle), np.sin(angle)]
    )
    return out.astype("f")


def dist(p):
    return np.linalg.norm(
        np.diff(p[..., :2], axis=-2, prepend=np.zeros(p.shape[:-2] + (1, 2))), axis=-1
    ).sum(-1)
