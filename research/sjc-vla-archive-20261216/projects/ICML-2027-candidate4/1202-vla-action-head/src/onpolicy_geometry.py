"""One-context continuous control interventions for the frozen TRAIN generator."""

import numpy as np
import torch

from continuous_policy import DrivingPolicy
from direct_actor import DirectActor, coordinates


RADII = np.array([.5, 1., 2.], dtype=np.float64)
ACCEL_UNIT = 1.0             # m/s²
CURVATURE_UNIT = .025         # m⁻¹
CONTROL_LIMIT = np.array([6., .26], dtype=np.float64)
PHYSICAL_UNIT = np.array([ACCEL_UNIT, CURVATURE_UNIT], dtype=np.float64)
AXIS_NAMES = ("accel_constant", "accel_early_late", "accel_mid_arc", "curve_constant", "curve_early_late",
              "curve_s_bend", "diagonal_constant", "diagonal_early_late", "heldout_combination")
ROLES = ("center", "train_axis", "heldout_combo", "expert")


def directions():
    positions = np.arange(8, dtype=np.float64) + .5
    q = [np.cos(k*np.pi*positions/8) * (np.sqrt(2) if k else 1) for k in range(4)]
    a, b, c, d = q
    z = np.zeros(8)
    templates = np.stack([(a,z),(b,z),(c,z),(z,a),(z,b),(z,c),(a,a),(b,-b),(.25*a+.40*d,-.45*a+.55*c+.15*d)], axis=0)
    templates = templates.swapaxes(1, 2)
    templates /= np.sqrt(np.mean(np.sum(templates**2, axis=-1), axis=-1))[:, None, None]
    return templates


def design():
    basis = directions()
    entries = [(-1, 0, 0., 0)]
    entries += [(a, sign, radius, 1 if a < len(AXIS_NAMES)-1 else 2)
                for a in range(len(AXIS_NAMES)) for radius in RADII for sign in (-1, 1)]
    entries.append((-1, 0, 0., 3))
    axis, sign, radius, role = np.asarray(entries).T
    keys = ["center", *(f"{AXIS_NAMES[a]}:{s:+d}:{r:g}" for a, s, r, _ in entries[1:-1]), "expert"]
    return {"axis_basis": basis, "axis_id": axis.astype(int), "sign": sign.astype(int), "radius": radius,
            "role": role.astype(int), "candidate_labels": np.asarray(keys)}


class FrozenCenter:
    def __init__(self, checkpoint, device):
        self.policy = DrivingPolicy(checkpoint, device)
        self.device = torch.device(device)
        self.hook = self.policy.model.control.register_forward_hook(self.capture)
        self.raw = None

    def capture(self, _module, _inputs, output):
        if self.raw is not None:
            raise ArithmeticError("The single-decision forward called the control decoder more than once")
        self.raw = output.detach().float()

    @torch.inference_mode()
    def one(self, z, mask, aux):
        image = torch.from_numpy(np.array(z, copy=True)).view(torch.bfloat16)
        output = self.policy.from_features(image, np.array(mask, copy=True), np.array(aux, copy=True))
        raw, self.raw = self.raw, None
        if raw is None or raw.shape != (1, 8, 2):
            raise ValueError("Expected eight pairs of pre-tanh controls")
        state = torch.as_tensor(np.array(aux[None], copy=True), device=self.device)
        replay = DirectActor.integrate(state, raw)[0].cpu().numpy()
        error = float(np.max(np.abs(output-replay)))
        if not np.isfinite(error) or error > 1e-6:
            raise ArithmeticError(f"Control capture and frozen deployed trajectory disagree by {error}")
        return output, raw[0].cpu().numpy(), error, bool(np.array_equal(output, replay))

    def close(self):
        self.hook.remove()


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def geometry(poses, center):
    delta = poses.astype(np.float64) - center
    l2 = np.linalg.norm(delta[..., :2], axis=-1)
    with torch.inference_mode():
        encoded = coordinates(torch.from_numpy(np.array(poses, copy=True))).numpy().astype(np.float64)
    return np.linalg.norm(encoded - encoded[0], axis=-1), np.sqrt(np.mean(l2**2, axis=-1)), np.abs(wrap(delta[..., 2])).max(axis=-1)


def guard_flags(aux, controls):
    command = np.tanh(controls) * CONTROL_LIMIT
    speed = float(np.clip(aux[16], 0, 35))
    hist_curvature = np.clip(-2 * aux[8] / (speed+1), -.18, .18)
    curvature = command[..., 1] + hist_curvature * np.exp(-np.arange(1, 9)/2)
    unconstrained_speed = speed + .5 * np.cumsum(command[..., 0], axis=-1)
    terminal_speed = np.clip(unconstrained_speed, 0, 38)
    initial_speed = np.concatenate((np.broadcast_to(speed, (*terminal_speed.shape[:-1], 1)), terminal_speed[..., :-1]), axis=-1)
    distance = .25*(initial_speed + terminal_speed)
    return (unconstrained_speed < 0), (unconstrained_speed > 38), (np.abs(curvature * distance) > .8), distance.sum(axis=-1)


@torch.inference_mode()
def options(center, raw, aux, expert, layout, device):
    # Perturb physical acceleration and the controllable curvature part, then map back to logits.
    target = layout["axis_basis"][layout["axis_id"][1:-1]] * (layout["radius"][1:-1]*layout["sign"][1:-1])[:, None, None]
    existing_norm = np.tanh(raw.astype(np.float64))
    requested_norm = existing_norm[None] + target * PHYSICAL_UNIT / CONTROL_LIMIT
    clipped = np.abs(requested_norm) >= 1-1e-7
    bounded = np.clip(requested_norm, -1+1e-7, 1-1e-7)
    active_raw = np.arctanh(bounded).astype(np.float32)
    # Reuse the one deployment integral and the exact receiver auxiliary state for every proposal.
    real = torch.as_tensor(active_raw, device=device)
    observation = torch.as_tensor(np.array(aux[None], copy=True), device=device).expand(len(real), -1)
    perturbed = DirectActor.integrate(observation, real).cpu().numpy()
    actual_radius = np.sqrt(np.mean(np.sum(((np.tanh(active_raw.astype(np.float64)) - existing_norm[None])*CONTROL_LIMIT/PHYSICAL_UNIT)**2, axis=-1), axis=-1))
    all_poses = np.concatenate((center[None], perturbed, expert[None]), axis=0).astype(np.float32)
    all_logits = np.concatenate((raw[None],active_raw,np.full((1,8,2), np.nan, dtype=np.float32)), axis=0)
    phi, xy, yaw = geometry(all_poses, center)
    unique_poses, route = [], []
    hashed = {}
    for pose in all_poses:
        # Canonicalize signed zero only. Distinct near-boundary trajectories keep their own native simulations.
        key = np.where(pose == 0, np.float32(0), pose).tobytes()
        if key not in hashed:
            hashed[key] = len(unique_poses)
            unique_poses.append(pose)
        route.append(hashed[key])
    route = np.asarray(route, dtype=np.int16)
    _, first = np.unique(route, return_index=True)
    canonical = np.zeros(len(route), dtype=bool)
    canonical[first] = True
    useful = (phi >= 1e-4) & ((xy >= .02) | (yaw >= .005))
    low, high, turn, arc = guard_flags(aux, all_logits[:-1])
    if not np.isfinite(all_poses).all() or not np.isfinite(all_logits[:-1]).all():
        raise ValueError("Continuous menu should be finite")
    telemetry = dict(poses=all_poses, control=all_logits, requested_control_delta=np.concatenate((np.zeros((1,8,2)),target,np.zeros((1,8,2)))),
                     realized_radius=np.r_[0., actual_radius, np.nan], phi_distance=phi, waypoint_xy_rms_m=xy,
                     max_heading_change_rad=yaw, canonical=canonical, geometry_nontrivial=useful,
                     normalized_control_clip_count=np.r_[0,clipped.sum(axis=(1,2)),0],
                     speed_min_clip_count=np.r_[low.sum(axis=1),0], speed_max_clip_count=np.r_[high.sum(axis=1),0],
                     turn_clip_count=np.r_[turn.sum(axis=1),0], path_length_m=np.r_[arc, np.nan])
    return np.asarray(unique_poses), route, telemetry
