"""Observed-camera corridor masks for parallel trajectory scoring."""
import numpy as np

from tools.qwen_drive_64.trajectory_local_geometry import project_current


POLICY = 'current3cam_blocks4x4_corridor3m_z0_1_spacing1m_min20m_v1'
FIELDS = {
    'intrinsics': (3, 3, 3), 'sensor2lidar_rotation': (3, 3, 3),
    'sensor2lidar_translation': (3, 3), 'distortion': (3, 5),
    'lidar2ego': (4, 4), 'original_image_hw': (3, 2),
}


def corridor_block_mask(trajectories, calibration):
    """Read blocks crossed by the predicted corridor, with a slow-car lookahead.

    The minimum20m lookahead is our explicit experiment choice. Projection is
    a fixed prior; it does not claim visibility, occupancy or collision labels.
    """
    trajectories = np.asarray(trajectories, dtype=np.float64)
    if trajectories.shape != (64, 8, 3) or not np.isfinite(trajectories).all():
        raise ValueError('corridor reading requires finite64x8x3 candidate coordinates')
    paths = []
    for trajectory in trajectories:
        poses = np.concatenate([np.zeros((1, 3)), trajectory])
        poses[:, 2] = np.unwrap(poses[:, 2])
        distance = np.concatenate([[0.], np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=-1).cumsum()])
        if distance[-1] < 20.:
            end = poses[-1].copy()
            end[:2] += (20. - distance[-1]) * np.asarray([np.cos(end[2]), np.sin(end[2])])
            poses = np.concatenate([poses, end[None]])
            distance = np.concatenate([distance, [20.]])
        # Discard zero-distance repeats for interpolation, retaining the last
        # pose at that distance. Bound pathological long proposals' mask cost.
        keep = np.concatenate([np.diff(distance) > 1e-8, [True]])
        poses = poses[keep]; distance = distance[keep]
        sample = np.linspace(0., distance[-1], min(257, int(np.ceil(distance[-1])) + 1))
        center = np.stack([np.interp(sample, distance, poses[:, axis]) for axis in range(3)], axis=-1)
        normal = np.stack([-np.sin(center[:, 2]), np.cos(center[:, 2])], axis=-1)
        xy = center[:, None, :2] + normal[:, None] * np.asarray([-1.5, 0., 1.5])[None, :, None]
        xy = np.broadcast_to(xy[:, :, None], (len(center), 3, 2, 2))
        height = np.broadcast_to(np.asarray([0., 1.])[None, None, :, None], (len(center), 3, 2, 1))
        paths.append(np.concatenate([xy, height], axis=-1).reshape(-1, 3))
    points = np.full((64, max(len(path) for path in paths), 3), np.nan)
    for index, path in enumerate(paths): points[index, :len(path)] = path
    blocks = np.zeros((64, 3, 4, 4), dtype=np.bool_)
    for camera in range(3):
        pixels, valid = project_current(points, calibration, camera)
        height, width = calibration['original_image_hw'][camera]
        candidate, point = np.nonzero(valid)
        uv = pixels[candidate, point]
        columns = np.clip(np.floor((uv[:, 0] + .5) / width * 4).astype(np.int64), 0, 3)
        rows = np.clip(np.floor((uv[:, 1] + .5) / height * 4).astype(np.int64), 0, 3)
        blocks[candidate, camera, rows, columns] = True
    # Each4x4 image block contains4x6 of the16x24 cached visual tokens.
    return blocks.repeat(4, axis=2).repeat(6, axis=3).reshape(64, 1152)


def batch_corridor_masks(trajectories, calibrations):
    return np.stack([corridor_block_mask(candidate, calibration)
                     for candidate, calibration in zip(trajectories, calibrations)])
