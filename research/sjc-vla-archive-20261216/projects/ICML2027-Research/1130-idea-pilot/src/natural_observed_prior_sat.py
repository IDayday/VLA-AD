"""Conditional contact labels inside a partitioned historical-pose uncertainty box."""

from itertools import product
from time import perf_counter

import numpy as np

from natural_actor_transfer_sat import EPS, HIT, SAFE, UNKNOWN, angles


def split_box(center, radius, bins):
    lo, hi = center - radius, center + radius
    lo[2:4] = np.maximum(lo[2:4], 1e-6)
    edge = [np.linspace(a, b, n+1) for a, b, n in zip(lo, hi, bins, strict=True)]
    lower = np.asarray(list(product(*(x[:-1] for x in edge))))
    upper = np.asarray(list(product(*(x[1:] for x in edge))))
    return lower, upper


def rotated_lateral(v):
    return v[..., [1, 0]] * [-1, 1]


class Envelope:
    """Freeze nominal axes and per-cell motion bounds before seeing any candidate or probe outcome."""

    def __init__(self, lower, upper, delta, delta_yaw, motion_radius, presence):
        midpoint = (lower + upper) / 2
        radius = (upper - lower) / 2
        yaw = midpoint[:, 4, None] + delta_yaw[None]
        fwd = angles(yaw)
        lateral = rotated_lateral(fwd)
        self.actor_axes = np.stack((fwd, lateral), axis=-2)
        self.center = midpoint[:, None, :2] + delta[None]
        self.center_radius = radius[:, None, :2] + motion_radius[None, :, :2]
        angular = np.minimum(np.pi, radius[:, 4, None] + motion_radius[None, :, 2])
        # Hausdorff change of a footprint under any admitted rotation, using its largest circumradius.
        pad = 2 * np.sin(angular / 2) * np.hypot(upper[:, 2, None], upper[:, 3, None]) / 2
        self.outer = upper[:, None, 2:4] / 2 + pad[..., None]
        self.inner = lower[:, None, 2:4] / 2 - pad[..., None]
        self.inner_live = (self.inner > 0).all(axis=-1)
        self.presence = np.asarray(presence, dtype=bool)

    def states(self, path, dimensions):
        length, width, offset = dimensions
        fwd = angles(path[:, 2])
        lateral = rotated_lateral(fwd)
        ego_center = path[:, :2] + offset * fwd
        ego_axes = np.stack((fwd, lateral), axis=-2)
        axes = np.concatenate((np.broadcast_to(ego_axes, self.actor_axes.shape), self.actor_axes), axis=-2)
        projection = abs(np.sum(axes * (self.center - ego_center)[..., None, :], axis=-1))
        shift = np.sum(abs(axes) * self.center_radius[..., None, :], axis=-1)
        ego_support = abs(np.sum(axes * fwd[None, :, None, :], axis=-1)) * (length / 2)
        ego_support += abs(np.sum(axes * lateral[None, :, None, :], axis=-1)) * (width / 2)
        fx = abs(np.sum(axes * self.actor_axes[..., 0, :][..., None, :], axis=-1))
        fy = abs(np.sum(axes * self.actor_axes[..., 1, :][..., None, :], axis=-1))
        outer_support = ego_support + self.outer[..., 0, None] * fx + self.outer[..., 1, None] * fy
        inner_support = ego_support + self.inner[..., 0, None] * fx + self.inner[..., 1, None] * fy
        possible = np.any(((projection <= outer_support + shift + EPS).all(axis=-1)) & self.presence, axis=-1)
        certain = np.any(((projection + shift <= inner_support - EPS).all(axis=-1))
                         & self.inner_live & self.presence, axis=-1)
        if np.any(certain & ~possible):
            raise ValueError("A certified hit escapes the matching outer geometry")
        return np.where(certain, HIT, np.where(possible, UNKNOWN, SAFE)).astype(np.int8)


def unanimous(geometry, alive):
    if not alive.any():
        return np.zeros(len(geometry), dtype=np.int8)
    selected = geometry[:, alive]
    return np.where(np.all(selected == selected[:, :1], axis=1), selected[:, 0], UNKNOWN)


def run_pair(paths, probe_contact, dimensions, phase, radius, bins, delta, yaw, dynamics, present):
    started = perf_counter()
    box = split_box(phase, radius, bins)
    envelope = Envelope(*box, delta, yaw, dynamics, present)
    targets = np.stack([envelope.states(path, dimensions) for path in paths[:-4]])
    all_alive = np.ones(len(box[0]), dtype=bool)
    pred0 = unanimous(targets, all_alive)
    zero_s = perf_counter() - started
    active_started = perf_counter()
    alive = all_alive.copy()
    for path, hit in zip(paths[-4:], probe_contact, strict=True):
        alive &= envelope.states(path, dimensions) != (SAFE if hit else HIT)
    pred4 = unanimous(targets, alive)
    four_extra_s = perf_counter() - active_started
    return {"labels_zero": pred0.tolist(), "labels_four": pred4.tolist(), "support_cells_zero": int(len(alive)),
            "support_cells_four": int(alive.sum()), "zero_solver_seconds": zero_s, "four_extra_solver_seconds": four_extra_s}


def nominal_history(paths, phase, dimensions, delta):
    zeros = np.zeros((paths.shape[1], 3))
    outer = Envelope(phase[None], phase[None], delta, zeros[:, 0], zeros, np.ones(len(zeros), dtype=bool))
    # At exact arithmetic contact includes touching; the possible result includes numerical boundary ties.
    return [int(HIT if outer.states(p, dimensions)[0] != SAFE else SAFE) for p in paths]
