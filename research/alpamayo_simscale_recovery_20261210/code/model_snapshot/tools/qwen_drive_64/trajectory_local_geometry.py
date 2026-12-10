"""Candidate-query geometry using only observed current-camera calibration.

Future *query coordinates* are permitted. No future observation, annotation,
map, score or human trajectory is consumed here.
"""
import cv2
import numpy as np


POLICY = 'observed_current3cam_corridor3m_z0_1p5_support_nearest96_v1'
CURRENT_INDICES = np.concatenate([np.arange(c * 432 + 48, c * 432 + 432) for c in range(3)])


def corridor_points(trajectories):
    trajectories = np.asarray(trajectories, dtype=np.float64)
    if trajectories.shape != (64, 8, 3) or not np.isfinite(trajectories).all():
        raise ValueError('local geometry requires the actual finite64x8x3 queries')
    poses = np.concatenate([np.zeros((64, 1, 3)), trajectories], axis=1)
    poses[..., 2] = np.unwrap(poses[..., 2], axis=1)
    fraction = np.arange(1, 5, dtype=np.float64)[None, None, :, None] / 4
    interpolated = (poses[:, :-1, None] * (1 - fraction) + poses[:, 1:, None] * fraction).reshape(64, 32, 3)
    normal = np.stack([-np.sin(interpolated[..., 2]), np.cos(interpolated[..., 2])], axis=-1)
    xy = interpolated[..., None, :2] + normal[..., None, :] * np.asarray([-1.5, 0., 1.5])[None, None, :, None]
    xy = np.broadcast_to(xy[..., None, :], (64, 32, 3, 2, 2))
    z = np.broadcast_to(np.asarray([0., 1.5])[None, None, None, :, None], (64, 32, 3, 2, 1))
    return np.concatenate([xy, z], axis=-1).reshape(64, 192, 3)


def project_current(points, calibration, camera):
    """Ego -> lidar -> camera -> Brown-Conrady original-image pixels.

    An inverse-distortion round trip rejects off-domain polynomial folding;
    positive camera depth and the physical image bounds are both required.
    """
    points = np.asarray(points, dtype=np.float64)
    flat = points.reshape(-1, 3)
    lidar = calibration['lidar2ego']
    p_lidar = (flat - lidar[:3, 3]) @ lidar[:3, :3]
    p_camera = (p_lidar - calibration['sensor2lidar_translation'][camera]) @ calibration['sensor2lidar_rotation'][camera]
    K = calibration['intrinsics'][camera]; distortion = calibration['distortion'][camera]
    height, width = calibration['original_image_hw'][camera]
    model = calibration.get('camera_models', ['opencv_pinhole'] * 3)[camera]
    depth = p_camera[:, 2]
    valid = depth > .1
    # Do not allow a division near/behind the camera to enter the polynomial.
    uv = np.full((len(flat), 2), np.nan, dtype=np.float64)
    indices = np.flatnonzero(valid)
    if len(indices):
        if model == 'ftheta':
            # NVIDIA FTheta: theta -> pixel radius, followed by [c,d;e,1].
            # https://nvidia.github.io/ncore/data/sensor_models.html
            parameters = calibration['ftheta_parameters'][camera]
            xyz = p_camera[indices]; radius = np.linalg.norm(xyz[:, :2], axis=-1)
            theta = np.arctan2(radius, xyz[:, 2])
            polynomial = parameters['angle_to_pixeldist_poly']
            if not polynomial or not any(polynomial):
                raise ValueError('FTheta rendering requires its supplied forward polynomial')
            delta = np.polynomial.polynomial.polyval(theta, polynomial)
            plane = xyz[:, :2] * (delta / np.maximum(radius, 1e-12))[:, None]
            c, d, e = parameters['linear_cde']
            if c == d == e == 0.: c = 1.
            uv[indices] = plane @ np.asarray([[c, d], [e, 1.]]).T + parameters['principal_point']
            maximum = parameters.get('max_angle', 0.)
            if maximum > 0.: valid[indices] &= theta <= maximum
        elif model == 'opencv_fisheye':
            coefficients = np.asarray(distortion[:4], dtype=np.float64)
            projected, _ = cv2.fisheye.projectPoints(p_camera[indices, None], np.zeros(3), np.zeros(3), K, coefficients)
            uv[indices] = projected.reshape(-1, 2)
        elif model == 'opencv_pinhole':
            projected, _ = cv2.projectPoints(p_camera[indices], np.zeros(3), np.zeros(3), K, distortion)
            uv[indices] = projected.reshape(-1, 2)
        else:
            raise ValueError('unsupported observed camera projection model: ' + str(model))
    if 'projection_scale' in calibration:
        uv *= np.asarray(calibration['projection_scale'][camera], dtype=np.float64)
    valid &= np.isfinite(uv).all(-1) & (uv[:, 0] >= -.5) & (uv[:, 0] < width - .5) & (uv[:, 1] >= -.5) & (uv[:, 1] < height - .5)
    indices = np.flatnonzero(valid)
    if len(indices) and model == 'opencv_pinhole':
        observed_uv = uv[indices]
        if 'projection_scale' in calibration:
            observed_uv = observed_uv / np.asarray(calibration['projection_scale'][camera], dtype=np.float64)
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-10)
        if hasattr(cv2, 'undistortPointsIter'):
            restored = cv2.undistortPointsIter(observed_uv[:, None], K, distortion, None, None, criteria)
        else:
            # OpenCV5 exposes the iterative criteria on undistortPoints itself.
            restored = cv2.undistortPoints(observed_uv[:, None], K, distortion, R=None, P=None,
                                           criteria=criteria)
        restored = restored.reshape(-1, 2)
        original = p_camera[indices, :2] / p_camera[indices, 2:3]
        valid[indices] &= np.isfinite(restored).all(-1) & (np.abs(restored - original).max(-1) < 1e-5)
    return uv.reshape(*points.shape[:-1], 2), valid.reshape(points.shape[:-1])


def pool_supports(native_height, native_width):
    """Actual adaptive_avg_pool2d bin supports, not linspace token positions."""
    if native_height < 16 or native_width < 24:
        raise ValueError('current-image cache requires native grids >=16x24')
    rows, columns = np.meshgrid(np.arange(16), np.arange(24), indexing='ij')
    return np.stack([np.floor(columns * native_width / 24), np.ceil((columns + 1) * native_width / 24),
                     np.floor(rows * native_height / 16), np.ceil((rows + 1) * native_height / 16)], -1).reshape(384, 4)


def path_mask(trajectories, calibration):
    """Nearest96 pooled supports to the projected3D candidate corridor.

    If no corridor point is visible, the local residual is disabled for that
    query. This is a geometric attention prior, not an occupancy/safety label.
    """
    points = corridor_points(trajectories)
    distances = np.full((64, 1152), np.inf)
    for camera in range(3):
        temporal, raw_height, raw_width = calibration['current_image_grid_thw'][camera]
        if temporal != 1 or raw_height % 2 or raw_width % 2:
            raise ValueError('native merge2 image grid differs')
        nh, nw = int(raw_height // 2), int(raw_width // 2)
        boxes = pool_supports(nh, nw)
        uv, valid = project_current(points, calibration, camera)
        height, width = calibration['original_image_hw'][camera]
        x = (uv[..., 0] + .5) / width * nw
        y = (uv[..., 1] + .5) / height * nh
        for start in range(0, 64, 8):
            stop = start + 8
            dx = np.maximum(np.maximum(boxes[None, None, :, 0] - x[start:stop, :, None],
                                       x[start:stop, :, None] - boxes[None, None, :, 1]), 0) / (nw / 24)
            dy = np.maximum(np.maximum(boxes[None, None, :, 2] - y[start:stop, :, None],
                                       y[start:stop, :, None] - boxes[None, None, :, 3]), 0) / (nh / 16)
            squared = np.where(valid[start:stop, :, None], dx * dx + dy * dy, np.inf)
            distances[start:stop, camera * 384:(camera + 1) * 384] = squared.min(1)
    visible = np.isfinite(distances).any(-1)
    selected = np.argsort(distances, axis=-1, kind='stable')[:, :96]
    mask = np.zeros((64, 1152), dtype=bool)
    mask[np.arange(64)[:, None], selected] = True
    mask[~visible] = False
    return mask, visible
