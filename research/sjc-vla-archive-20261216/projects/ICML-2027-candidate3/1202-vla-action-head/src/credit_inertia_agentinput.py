"""Stateless inertial re-ranking using only official NAVSIM AgentInput fields."""

from dataclasses import dataclass
from math import cos, sin

import numpy as np

from credit_inertia import EgoObservation, Tracker, choose


COMMAND_GRID_SECONDS = 0.1
OBSERVED_GRID_SECONDS = 0.5
OVERLAP_STEPS = round(OBSERVED_GRID_SECONDS / COMMAND_GRID_SECONDS)
FIXED_STRENGTH = 0.005
FIXED_LIDAR_TO_EGO = np.eye(4, dtype=np.float64)


def planar_quaternion(heading):
    return (cos(heading * 0.5), 0.0, 0.0, sin(heading * 0.5))


def wrap(angle):
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def states(agent_input):
    """Return the four local SE2 observations, body velocity/acceleration and route commands."""
    if len(agent_input.ego_statuses) != 4 or len(agent_input.cameras) != 4:
        raise ValueError("Expected exactly four official observed slots")
    rows = []
    for status in agent_input.ego_statuses:
        if status.in_global_frame:
            raise ValueError("This policy accepts only the official request-local frame")
        record = np.r_[status.ego_pose, status.ego_velocity, status.ego_acceleration, status.driving_command]
        if record.shape != (11,) or not np.isfinite(record).all():
            raise ValueError("Malformed local EgoStatus")
        rows.append(record.astype(np.float32))
    return np.stack(rows)


def prefix_states(local):
    records = []
    for row in local:
        records.append({"ego2global_translation": (float(row[0]), float(row[1]), 0.0),
                        "ego2global_rotation": planar_quaternion(float(row[2])),
                        "ego_dynamic_state": row[3:7], "driving_command": row[7:11]})
    return records


def earlier_history(local):
    old, following = local[:2]
    invented = old.copy()
    invented[:2] = 2.0 * old[:2] - following[:2]
    invented[2] = wrap(old[2] + wrap(old[2] - following[2]))
    return np.concatenate((invented[None], local[:3]), axis=0)


def camera_fields(camera):
    if camera.image is None:
        return None
    if camera.image.ndim != 3 or camera.image.shape[-1] not in (3, 4):
        raise ValueError("The request camera must supply decoded RGB pixels")
    arrays = (camera.sensor2lidar_rotation, camera.sensor2lidar_translation, camera.intrinsics, camera.distortion)
    if any(value is None for value in arrays):
        return None
    rotation, translation, intrinsics, distortion = (np.asarray(x, dtype=np.float64) for x in arrays)
    from_ego = rotation.T @ FIXED_LIDAR_TO_EGO[:3, :3].T
    offset = -from_ego @ FIXED_LIDAR_TO_EGO[:3, 3] - rotation.T @ translation
    calibration = np.r_[from_ego.ravel(), offset.ravel(), intrinsics.ravel(), distortion.ravel(), camera.image.shape[1::-1]]
    if calibration.shape != (28,) or not np.isfinite(calibration).all() or np.linalg.det(from_ego) < .999:
        raise ValueError("Unexpected camera calibration in the official observation")
    return camera.image, calibration.astype(np.float32)


@dataclass(frozen=True)
class ModelInput:
    rgb: np.ndarray
    calibration: np.ndarray
    history: tuple


def model_inputs(agent_input):
    """Using only this request, form inputs for the current and preceding policy calls."""
    local = states(agent_input)
    images = [camera_fields(cameras.cam_f0) for cameras in agent_input.cameras[-2:]]
    if images[1] is None:
        raise ValueError("This same-camera VLA requires a calibrated current front image")
    current = ModelInput(*images[1], tuple(prefix_states(local)))
    earlier = None if images[0] is None else ModelInput(*images[0], tuple(prefix_states(earlier_history(local))))
    return current, earlier, local


def tracker_state(local_status, prior=False):
    """The two times only set a physical 0.5 s interval on a request-local clock."""
    x, y, yaw = map(float, local_status[:3])
    timepoint = 0 if prior else int(OBSERVED_GRID_SECONDS * 1_000_000)
    return EgoObservation("", "", "", timepoint, (x, y), planar_quaternion(yaw), tuple(local_status[3:7]))


def candidate_compatibility(tracker, local, ids, prior_id):
    """Use fixed-grid local geometry only; a missing previous camera results in neutral EC."""
    if prior_id == -1:
        return np.ones(len(ids), dtype=bool), False
    if not 0 <= prior_id < len(tracker.vocabulary):
        raise ValueError("The earlier action does not belong to the same frozen vocabulary")
    now = tracker_state(local[-1])
    current = tracker.run(now, tracker.vocabulary[ids])
    before = tracker_state(local[-2], prior=True)
    reference = tracker.run(before, tracker.vocabulary[prior_id:prior_id + 1])
    return tracker.comfort_matrix(reference, current, OVERLAP_STEPS)[0], True


def rerank(agent_input, tracker: Tracker, ids, scores, prior_id):
    """Choose from an already frozen K64; the caller's prior policy sees model_inputs only."""
    local = states(agent_input)
    earlier_frame = camera_fields(agent_input.cameras[-2].cam_f0)
    earlier_plan = int(prior_id) if earlier_frame is not None else -1
    match, available = candidate_compatibility(tracker, local, ids, earlier_plan)
    choice = choose(scores, match, FIXED_STRENGTH)
    return int(ids[choice]), match, available
