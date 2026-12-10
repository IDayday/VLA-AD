"""Project a nominal ego volume at each candidate point into observed cameras."""
import numpy as np

from tools.qwen_drive_64.trajectory_local_geometry import project_current


SPEC = 'observed3cam_waypoint_nominal5x2p2x1p5m_soft_region16x24_v1'


def waypoint_volume_masks(trajectories, calibration):
    poses = np.asarray(trajectories, dtype=np.float64)
    if poses.shape != (64, 8, 3) or not np.isfinite(poses).all():
        raise ValueError('point projection requires finite native64x8 candidates')
    # A fixed nominal vehicle volume is an attention prior, not detected
    # occupancy, visibility, measured road height or a safety guarantee.
    offsets = np.array([[x, y, z] for x in (-1., 4.) for y in (-1.1, 1.1)
                        for z in (0., 1.5)]+[[1.5, 0., .75]])
    c, s = np.cos(poses[..., 2, None]), np.sin(poses[..., 2, None])
    x = poses[..., 0, None]+c*offsets[:, 0]-s*offsets[:, 1]
    y = poses[..., 1, None]+s*offsets[:, 0]+c*offsets[:, 1]
    z = np.broadcast_to(offsets[:, 2], x.shape)
    points = np.stack((x, y, z), -1)
    masks = []
    ys, xs = np.meshgrid((np.arange(16)+.5)/16, (np.arange(24)+.5)/24, indexing='ij')
    for camera in range(3):
        uv, valid = project_current(points, calibration, camera)
        height, width = calibration['original_image_hw'][camera]
        u, v = (uv[..., 0]+.5)/width, (uv[..., 1]+.5)/height
        left = np.where(valid, u, np.inf).min(-1)-1./24
        right = np.where(valid, u, -np.inf).max(-1)+1./24
        top = np.where(valid, v, np.inf).min(-1)-1./16
        bottom = np.where(valid, v, -np.inf).max(-1)+1./16
        mask = ((xs >= left[..., None, None]) & (xs <= right[..., None, None])
                & (ys >= top[..., None, None]) & (ys <= bottom[..., None, None])
                & valid.any(-1)[..., None, None])
        masks.append(mask.reshape(64, 8, 384))
    return np.concatenate(masks, -1)


def batch_waypoint_volume_masks(trajectories, calibrations):
    return np.stack([waypoint_volume_masks(poses, calibration)
                     for poses, calibration in zip(trajectories, calibrations)])
