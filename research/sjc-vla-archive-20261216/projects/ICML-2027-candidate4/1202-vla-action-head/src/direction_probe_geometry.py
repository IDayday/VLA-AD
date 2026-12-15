"""Recover and perturb the frozen direct actor's physical control knots."""

import numpy as np
import torch

from direct_actor import DirectActor
from policy import DrivingPolicy


AXES = ("vision", "time_shuffle", "matched_other_pair", "conditional_covariance", "toward_conditional_mean")
LEVELS = np.array([-1.0, -.5, .5, 1.0])
EPSILON = 1e-7


class FrozenActor:
    def __init__(self, checkpoint, device):
        self.policy = DrivingPolicy(checkpoint, device)
        self.tap = None
        self.hook = self.policy.model.control.register_forward_hook(self.capture)
        self.parity = {"queries": 0, "exact_queries": 0, "max_abs_error": 0.0}

    def capture(self, _layer, _inputs, output):
        if self.tap is not None:
            raise ValueError("Expected exactly one control decoder invocation per singleton")
        self.tap = output.detach().float()

    @torch.inference_mode()
    def run(self, image, mask, aux):
        if self.tap is not None:
            raise ValueError("Stale control decoder output")
        packed = torch.from_numpy(np.array(image, copy=True)).view(torch.bfloat16)
        factual = self.policy.from_features(packed, np.array(mask, copy=True), np.array(aux, copy=True))
        raw, self.tap = self.tap, None
        if raw is None or raw.shape != (1, 8, 2):
            raise ValueError("Frozen actor did not emit eight control knots")
        state = torch.from_numpy(np.array(aux[None], copy=True)).to(raw.device)
        replay = DirectActor.integrate(state, raw)[0].float().cpu().numpy()
        error = float(np.max(np.abs(factual - replay)))
        if not np.isfinite(error) or error > 1e-6:
            raise ValueError(f"Direct policy and reintegrated captured controls differ by {error}")
        self.parity["queries"] += 1
        self.parity["exact_queries"] += int(np.array_equal(factual, replay))
        self.parity["max_abs_error"] = max(self.parity["max_abs_error"], error)
        return factual, raw[0].cpu().numpy(), raw.tanh()[0].cpu().numpy()

    def close(self):
        self.hook.remove()


def historical_curvature(aux):
    speed = np.clip(aux[..., 16], 0, 35)
    return np.clip(-2 * aux[..., 8] / (speed + 1), -.18, .18)


def dynamics(aux, normalized):
    """Physical controls and clipped state, with candidate axes after the scene axis."""
    extra = normalized.ndim - 3
    speed = np.clip(aux[:, 16], 0, 35).reshape(-1, *[1] * extra, 1)
    prior = historical_curvature(aux).reshape(-1, *[1] * extra, 1)
    acceleration = 6 * normalized[..., 0]
    curvature = .26 * normalized[..., 1] + prior * np.exp(-np.arange(1, 9)/2)
    unconstrained_speed = speed + .5 * np.cumsum(acceleration, axis=-1)
    terminal = np.clip(unconstrained_speed, 0, 38)
    initial = np.concatenate((np.broadcast_to(speed, (*terminal.shape[:-1], 1)), terminal[..., :-1]), axis=-1)
    distance = .25 * (initial + terminal)
    yaw_change = curvature * distance
    lateral_accel = ((terminal + initial) / 2)**2 * curvature
    return (acceleration, curvature, unconstrained_speed, terminal, distance, yaw_change, lateral_accel)


def geometry(poses, base):
    diff = poses - base
    yaw = np.abs(np.arctan2(np.sin(diff[..., 2]), np.cos(diff[..., 2])))
    xy = np.linalg.norm(diff[..., :2], axis=-1)
    chord = 3 * np.sin(yaw / 2)
    scaled = np.sqrt(np.mean((diff[..., 0]/5)**2 + (diff[..., 1]/2)**2 + chord**2, axis=-1))
    return scaled, np.sqrt(np.mean(xy**2, axis=-1)), yaw.max(axis=-1)


@torch.inference_mode()
def integrate(aux, controls):
    shape = controls.shape
    state = np.broadcast_to(aux.reshape(-1, *[1] * (controls.ndim - 3), 24), (*shape[:-2], 24)).copy()
    packed = torch.as_tensor(np.asarray(controls, dtype=np.float32).reshape(-1, 8, 2))
    raw = packed.clamp(-1 + EPSILON, 1 - EPSILON).atanh()
    return DirectActor.integrate(torch.from_numpy(state.reshape(-1, 24)), raw).numpy().reshape(*shape[:-2], 8, 3)


def build_menus(aux, p, v, base_u, directions):
    base_u = np.asarray(base_u, dtype=np.float64)
    direction_norm = np.linalg.norm(directions, axis=(-2, -1))
    visual_norm = direction_norm[:, :1]
    valid = (direction_norm > EPSILON).all(axis=1)
    normalized = directions * (visual_norm / np.maximum(direction_norm, EPSILON))[..., None, None]
    normalized[~valid] = 0
    # One symmetric feasibility radius controls every axis and both signs.
    margin = np.maximum(1 - EPSILON - np.abs(base_u), 0)
    nonzero = np.abs(normalized) > 0
    feasible = np.divide(margin[:, None], np.abs(normalized), where=nonzero, out=np.full_like(normalized, np.inf))
    radius = np.minimum(1, np.min(feasible, axis=(1, 2, 3)))
    radius[~valid] = 0
    unit = radius[:, None, None, None] * normalized
    steps = unit[:, :, None] * LEVELS[None, None, :, None, None]
    control_u = base_u[:, None, None] + steps
    main = integrate(aux, control_u)
    main[~valid | (radius == 0)] = p[~valid | (radius == 0), None, None]
    geo_main = geometry(main, p[:, None, None])[0]
    geo_target = geo_main.min(axis=1)[:, None, :]
    # Continuity guarantees a root between the original policy and each endpoint.
    low = np.zeros_like(geo_main)
    high = np.ones_like(geo_main)
    for _ in range(24):
        middle = (high + low) * .5
        candidate = integrate(aux, base_u[:, None, None] + middle[..., None, None] * steps)
        excess = geometry(candidate, p[:, None, None])[0] > geo_target
        high = np.where(excess, middle, high)
        low = np.where(excess, low, middle)
    geometry_scale = np.where(geo_target > EPSILON, (low + high) * .5, 0)
    geometry_u = base_u[:, None, None] + geometry_scale[..., None, None] * steps
    same_geometry = integrate(aux, geometry_u)
    same_geometry[geometry_scale == 0] = np.broadcast_to(p[:, None, None], same_geometry.shape)[geometry_scale == 0]
    exact_full = valid & (radius == 1)
    donor_error = np.abs(main[exact_full, 0, -1] - v[exact_full])
    donor_error[..., 2] = np.abs(np.arctan2(np.sin(donor_error[..., 2]), np.cos(donor_error[..., 2])))
    donor_geometry_error = geometry(main[exact_full, 0, -1], v[exact_full])[0]
    if donor_geometry_error.size and donor_geometry_error.max() > 2e-5:
        raise ValueError("Unshrunk visual +1 trajectory failed to reproduce the image-swapped trajectory")
    all_u = np.concatenate((base_u[:, None], control_u.reshape(-1, 20, 8, 2), geometry_u.reshape(-1, 20, 8, 2)), axis=1)
    all_poses = np.concatenate((p[:, None], main.reshape(-1, 20, 8, 3), same_geometry.reshape(-1, 20, 8, 3)), axis=1)
    geo, xy, yaw = geometry(all_poses, p[:, None])
    control_distance = np.linalg.norm(all_u - base_u[:, None], axis=(-2, -1))
    control_spread = np.ptp(control_distance[:, 1:21].reshape(-1, len(AXES), len(LEVELS)), axis=1)
    geometry_spread = np.ptp(geo[:, 21:].reshape(-1, len(AXES), len(LEVELS)), axis=1)
    if control_spread.max() > 1e-9 or geometry_spread.max() > 2e-5:
        raise ValueError(f"Unequal step radii: controls {control_spread.max()}, geometry {geometry_spread.max()}")
    acceleration, curvature, unclipped, speed, distance, yaw_change, lateral_accel = dynamics(aux, all_u)
    audits = dict(control_distance=control_distance, geometry_distance=geo, xy_rms_m=xy, yaw_max_rad=yaw,
                  physical_acceleration=acceleration, physical_curvature=curvature, terminal_speed=speed,
                  length_m=distance.sum(axis=-1), unclipped_speed=unclipped, yaw_change=yaw_change,
                  lateral_acceleration=lateral_accel, speed_low_clip=unclipped < 0, speed_high_clip=unclipped > 38,
                  yaw_clip=np.abs(yaw_change) > .8, direction_raw_norm=direction_norm, feasibility_radius=radius,
                  input_speed_low_clip=aux[:, 16] < 0, input_speed_high_clip=aux[:, 16] > 35,
                  geometry_scale=geometry_scale, geometry_target=geo_target[:, 0], donor_error=donor_error,
                  donor_geometry_error=donor_geometry_error, control_spread=control_spread,
                  geometry_spread=geometry_spread, valid=valid, normalized_controls=all_u)
    return all_poses, audits


def candidate_names():
    levels = ("minus1", "minus0.5", "plus0.5", "plus1")
    return np.array(["p", *(f"{panel}:{axis}:{step}" for panel in ("control", "geometry") for axis in AXES for step in levels)])
