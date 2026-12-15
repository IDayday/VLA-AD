"""Conservative interval certificates for one unknown target rectangle on a known reference line."""

import numpy as np


TIMES = np.arange(41, dtype=np.float64) * .1
GAP_RANGE = (-100., 100.)
LENGTH_RANGE = (.1, 24.1)
WIDTH_RANGE = (.1, 5.1)
GRIDS = {"fine": (.5, .5, .25), "coarse": (1., 1., .5)}
EPS = 1e-8
SAFE, UNKNOWN, HIT = -1, 0, 1


def angles(values):
    return np.stack((np.cos(values), np.sin(values)), axis=-1)


def continuous_edges(bounds, step):
    return np.linspace(*bounds, int(round((bounds[1] - bounds[0]) / step)) + 1)


def box_axes(path, target, yaw, lwo):
    length, width, offset = lwo
    ego_fwd, actor_fwd = angles(path[:, 2]), angles(yaw)
    ego_side = ego_fwd[:, [1, 0]] * [-1, 1]
    actor_side = actor_fwd[:, [1, 0]] * [-1, 1]
    axes = np.stack((ego_fwd, ego_side, actor_fwd, actor_side), axis=1)
    separation = target - path[:, :2] - offset * ego_fwd
    projections = np.einsum("taj,tj->ta", axes, separation)
    ego_support = length / 2 * np.abs(np.einsum("taj,tj->ta", axes, ego_fwd))
    ego_support += width / 2 * np.abs(np.einsum("taj,tj->ta", axes, ego_side))
    return (axes[:, :, 0], projections, ego_support, np.abs(np.einsum("taj,tj->ta", axes, actor_fwd)),
            np.abs(np.einsum("taj,tj->ta", axes, actor_side)))


def mark_ranges(gap_edges, lower, upper, valid, *, inner):
    """Mark cells fully covered by a certified hit interval or possibly hit at any point."""
    if inner:
        start = np.searchsorted(gap_edges[:-1], lower[valid], side="left")
        end = np.searchsorted(gap_edges[1:], upper[valid], side="right")
    else:
        start = np.searchsorted(gap_edges[1:], lower[valid], side="left")
        end = np.searchsorted(gap_edges[:-1], upper[valid], side="right")
    rows = np.nonzero(valid)[1]
    used = start < end
    changes = np.zeros((lower.shape[1], len(gap_edges)), dtype=np.int16)
    np.add.at(changes, (rows[used], start[used]), 1)
    np.add.at(changes, (rows[used], end[used]), -1)
    return np.cumsum(changes[:, :-1], axis=1, dtype=np.int16) > 0


def possible(terms, gap, half_l, half_w, valid, *, inner):
    coeff, base, ego, lf, wf = terms
    force = -EPS if inner else EPS
    radius = ego[:, :, None] + half_l[:, None, :] * lf[:, :, None] + half_w[:, None, :] * wf[:, :, None] + force
    a, b = coeff[:, :, None], base[:, :, None]
    moving = np.abs(a) > 1e-12
    # For a near-zero coefficient, conservatively account for the entire support of g.
    safety = np.abs(a) * max(abs(gap[0]), abs(gap[-1]))
    near = np.where(inner, np.abs(b) + safety <= radius, np.abs(b) - safety <= radius)
    left = np.divide(-radius - b, a, out=np.zeros_like(radius), where=moving)
    right = np.divide(radius - b, a, out=np.zeros_like(radius), where=moving)
    low = np.max(np.where(moving, np.minimum(left, right), -np.inf), axis=1)
    high = np.min(np.where(moving, np.maximum(left, right), np.inf), axis=1)
    feasible = (low <= high) & ~np.any(~moving & ~near, axis=1) & valid
    return mark_ranges(gap, low, high, feasible, inner=inner)


def domain(steps, position_error, yaw_error):
    gap_step, length_step, width_step = steps
    gap = continuous_edges(GAP_RANGE, gap_step)
    l0, l1 = continuous_edges(LENGTH_RANGE, length_step)[:-1], continuous_edges(LENGTH_RANGE, length_step)[1:]
    w0, w1 = continuous_edges(WIDTH_RANGE, width_step)[:-1], continuous_edges(WIDTH_RANGE, width_step)[1:]
    lower_l, lower_w = np.meshgrid(l0 / 2, w0 / 2, indexing="ij")
    upper_l, upper_w = np.meshgrid(l1 / 2, w1 / 2, indexing="ij")
    pad = position_error[:, None] + 2 * np.sin(yaw_error[:, None] / 2) * np.hypot(upper_l.ravel(), upper_w.ravel())
    return gap, lower_l.ravel() - pad, lower_w.ravel() - pad, upper_l.ravel() + pad, upper_w.ravel() + pad


def candidate_states(path, displacement, yaw, presence, lwo, cells):
    gap, il, iw, ol, ow = cells
    geom = box_axes(path, displacement, yaw, lwo)
    outer = possible(geom, gap, ol, ow, presence[:, None], inner=False)
    inner = possible(geom, gap, il, iw, presence[:, None] & (il > 0.) & (iw > 0.), inner=True)
    if np.any(inner & ~outer):
        raise ValueError("An inner contact escaped the outer envelope")
    return np.where(inner, HIT, np.where(outer, UNKNOWN, SAFE)).ravel().astype(np.int8)


def solve(paths, displacement, yaw, presence, probes, lwo, steps, position_error, yaw_error):
    """Use only four measured actions to prune, then evaluate seven unseen actions."""
    if paths.shape != (11, 41, 3) or probes.shape != (4,) or len(yaw) != 41:
        raise ValueError("Unexpected frozen 41-tick or action layout")
    cells = domain(steps, position_error, yaw_error)
    alive = np.ones((len(cells[0]) - 1) * cells[1].shape[1], dtype=bool)
    total = len(alive)
    for path, hit in zip(paths[7:], probes, strict=True):
        state = candidate_states(path, displacement, yaw, presence, lwo, cells)
        alive &= state != (SAFE if hit else HIT)
    support = int(alive.sum())
    if not support:
        return np.zeros(7, dtype=np.int8), support, total
    pred = []
    for path in paths[:7]:
        relevant = candidate_states(path, displacement, yaw, presence, lwo, cells)[alive]
        pred.append(int(relevant[0]) if np.all(relevant == relevant[0]) else UNKNOWN)
    return np.asarray(pred, dtype=np.int8), support, total
