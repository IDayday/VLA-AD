"""World4Scorer's causal penalty using the official NAVSIM LQR and EC helper."""

import numpy as np
from scipy.interpolate import interp1d


INTERVAL = 0.1


def base_scores(logits):
    logits = np.asarray(logits, dtype=np.float32)
    probability = np.reciprocal(1.0 + np.exp(-logits))
    nc, dac, ddc, ttc, ep, tlc, lk, hc = np.moveaxis(probability, -1, 0)
    return nc * dac * ddc * tlc * ((5 * ep + 5 * ttc) + 2 * lk + 2 * hc) / 14


def proposal_states(paths, ego):
    """Vectorize the official global transform and microsecond interpolation."""
    from nuplan.common.geometry.compute import principal_value
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_state_to_state_array

    state = ego_state_to_state_array(ego)
    pose = state[:3]
    x, y, angle = np.moveaxis(np.asarray(paths, dtype=np.float64), -1, 0)
    cosine, sine = np.cos(pose[2]), np.sin(pose[2])
    absolute = np.stack((pose[0] + cosine * x - sine * y,
                         pose[1] + sine * x + cosine * y,
                         principal_value(pose[2] + angle)), axis=-1)
    points = np.concatenate((np.broadcast_to(pose, (len(paths), 1, 3)), absolute), axis=1)
    points[:, :, 2] = np.unwrap(points[:, :, 2], axis=1)
    time_s = ego.time_point.time_s
    knots = [ego.time_point.time_us, *(int(t * 1e6) for t in time_s + np.arange(1, 9) * 0.5)]
    target = np.array([int(t * 1e6) for t in np.arange(0.0, 4.0 + INTERVAL, INTERVAL) + time_s])
    target = np.clip(target, knots[0], knots[-1])
    interpolated = interp1d(knots, points, axis=1)(target)
    interpolated[:, :, 2] = principal_value(interpolated[:, :, 2])
    result = np.zeros((*interpolated.shape[:2], len(state)), dtype=np.float64)
    result[:, 0] = state
    result[:, :, :3] = interpolated
    return result


def reference_states(paths, ego):
    """The SDK transform used by the upstream inertial re-ranking script."""
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    coarse = TrajectorySampling(num_poses=8, interval_length=0.5)
    fine = TrajectorySampling(num_poses=40, interval_length=INTERVAL)
    return np.stack([get_trajectory_as_array(transform_trajectory(Trajectory(track, coarse), ego),
                                              fine, ego.time_point) for track in paths])


def rollout(paths, ego, simulator):
    return simulator.simulate_proposals(proposal_states(paths, ego), ego)


def comfort(current, previous, step):
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort

    assert 0 < step < current.shape[1] - 6
    now = current[:, :-step]
    before = np.broadcast_to(previous[step:], now.shape)
    return ego_is_two_frame_extended_comfort(now, before, np.arange(now.shape[1]) * INTERVAL)


def choose(scores, compatible):
    # The log-score form and this product have the same ordering for positive scores.
    return int(np.argmax(scores.astype(np.float64) * (0.01 + 0.99 * compatible)))
