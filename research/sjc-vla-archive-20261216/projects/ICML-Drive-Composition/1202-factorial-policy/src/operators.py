"""Interventions on ego-frame waypoints (x, y, heading); origin is time zero."""
import numpy as np


def _states(plan):
    value = np.array(plan, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 3 or not np.isfinite(value).all() or not len(value):
        raise ValueError("expected finite N x 3 poses")
    return np.vstack([np.zeros(3), value])


def compose(geometry, timing, mode="arc", extension=None, distance=None):
    g, t = _states(geometry), _states(timing)
    if g.shape != t.shape:
        raise ValueError("matched horizon required")
    if distance is None and np.array_equal(g, t):
        return g[1:].copy()
    if extension is not None:
        if mode != "arc":
            raise ValueError("extension applies only to arc transport")
        g = np.vstack([g, _states(extension)[1:]])
    delta = np.diff(g[:, :2], axis=0)
    ds = np.linalg.norm(delta, axis=1)
    dt = np.linalg.norm(np.diff(t[:, :2], axis=0), axis=1)
    if distance is not None:
        if dt.sum() > 1e-10:
            dt *= float(distance) / dt.sum()
        else:
            dt[:] = float(distance) / len(dt)
    yaw = np.unwrap(g[:, 2])
    dirs = np.stack((np.cos(yaw[1:]), np.sin(yaw[1:])), axis=1)
    np.divide(delta, ds[:, None], out=dirs, where=ds[:, None] > 1e-10)
    if mode == "polar":
        return np.column_stack([np.cumsum(dirs * dt[:, None], axis=0), g[1:, 2]])
    if mode != "arc":
        raise ValueError(mode)
    s = np.r_[0., np.cumsum(ds)]
    u = np.cumsum(dt)
    keep = np.r_[True, np.diff(s) > 1e-10]
    last = int(np.flatnonzero(keep)[-1])
    tail = np.maximum(u - s[last], 0.)
    tangent = dirs[last - 1] if last else np.array([1., 0.])
    xy = np.column_stack([np.interp(u, s[keep], g[keep, k]) for k in (0, 1)])
    heading = np.interp(u, s[keep], yaw[keep])
    return np.column_stack([xy + tail[:, None] * tangent, np.arctan2(np.sin(heading), np.cos(heading))])


def intervention_bank(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    mean = (a + b) / 2
    yaw_diff = b[:, 2] - a[:, 2]
    mean[:, 2] = a[:, 2] + .5 * np.arctan2(np.sin(yaw_diff), np.cos(yaw_diff))
    return {"aa": a, "bb": b, "ab": compose(a,b), "ba": compose(b,a),
            "polar_ab": compose(a,b,"polar"), "polar_ba": compose(b,a,"polar"), "mean": mean}

def extended_bank(a, b, extra_a, extra_b):
    out = intervention_bank(a, b)
    out["ext_ab"] = compose(a, b, extension=extra_a)
    out["ext_ba"] = compose(b, a, extension=extra_b)
    length_a, length_b = [np.linalg.norm(np.diff(_states(x)[:, :2], axis=0), axis=1).sum() for x in (a, b)]
    # Factor order: geometry, total distance, unit-normalized time profile.
    out["aba"] = compose(a, a, extension=extra_a, distance=length_b)
    out["aab"] = compose(a, b, extension=extra_a, distance=length_a)
    out["bab"] = compose(b, b, extension=extra_b, distance=length_a)
    out["bba"] = compose(b, a, extension=extra_b, distance=length_b)
    return out
