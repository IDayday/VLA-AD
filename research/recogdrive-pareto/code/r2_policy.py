"""Smooth, bounded terminal residual actions on the predicted tangent. No evaluator at inference."""

from pathlib import Path
import numpy as np, json

H = Path("outputs/r2")
# Metres at the 4s endpoint. The first column is always the unmodified planner.
A = np.array(
    [
        0.0,
        0.25,
        0.50,
        0.75,
        1.0,
        1.5,
        2.0,
        2.75,
        3.5,
        5.0,
        -0.25,
        -0.5,
        -0.75,
        -1.0,
        -1.5,
        -2.5,
    ],
    np.float32,
)


def family(p):
    p = np.asarray(p, np.float32)
    assert p.ndim == 3 and p.shape[1:] == (8, 3)
    heading = p[:, :, 2]
    t = np.arange(1, 9, dtype=np.float32) / 8
    d = (
        np.stack([np.cos(heading), np.sin(heading), np.zeros_like(heading)], 2)
        * t[None, :, None] ** 2
    )
    # Cap braking when the nominal displacement is very small.
    shifts = np.maximum(A[None, :], -0.3 * np.maximum(p[:, -1, 0:1], 0.0))
    q = p[:, None] + d[:, None] * shifts[:, :, None, None]
    q[:, :, :, 0] = np.clip(q[:, :, :, 0], -1.57, 65.17)
    q[:, :, :, 1] = np.clip(q[:, :, :, 1], -19.68, 22.32)
    q[:, 0] = p
    assert np.array_equal(q[:, 0], p) and np.isfinite(q).all()
    return q


def save(p, **d):
    temp = p.with_suffix(".part")
    with temp.open("wb") as f:
        np.savez(f, **d)
    temp.replace(p)
