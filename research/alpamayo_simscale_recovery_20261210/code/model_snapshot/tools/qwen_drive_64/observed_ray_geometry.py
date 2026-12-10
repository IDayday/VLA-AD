"""Ego-frame camera-ray priors for the existing pooled visual observations.

Ground intersections are nominal flat-ground positions, not measured depth.
Only current calibration is used. No future labels or maps enter this encoder.
"""
from functools import lru_cache

import cv2
import numpy as np


SPEC = 'observed_current3cam_nominal16x24_ray_origin_plucker_ground12_v1'
DIM = 12


def _camera_rays(pixels, calibration, camera):
    model = calibration.get('camera_models', ['opencv_pinhole'] * 3)[camera]
    if 'projection_scale' in calibration:
        pixels = pixels / np.asarray(calibration['projection_scale'][camera])
    if model == 'ftheta':
        parameters = calibration['ftheta_parameters'][camera]
        c, d, e = parameters['linear_cde']
        if c == d == e == 0.:
            c = 1.
        plane = np.linalg.solve(np.asarray([[c, d], [e, 1.]]),
                                (pixels-parameters['principal_point']).T).T
        radius = np.linalg.norm(plane, axis=-1)
        polynomial = parameters['angle_to_pixeldist_poly']
        if not polynomial or not any(polynomial):
            raise ValueError('FTheta ray encoding needs the supplied forward polynomial')
        maximum = parameters.get('max_angle', 0.) or (np.pi-1e-3)
        angles = np.linspace(0., maximum, 4097)
        radii = np.polynomial.polynomial.polyval(angles, polynomial)
        if np.any(np.diff(radii) <= 0):
            raise ValueError('FTheta pixel-radius polynomial must be invertible in its valid domain')
        if np.any(radius > radii[-1]):
            raise ValueError('pooled image ray lies outside the supplied FTheta domain')
        theta = np.interp(radius, radii, angles)
        rays = np.concatenate([plane * (np.sin(theta)/np.maximum(radius, 1e-12))[:, None],
                               np.cos(theta)[:, None]], -1)
    else:
        intrinsic = np.asarray(calibration['intrinsics'][camera], dtype=np.float64)
        distortion = np.asarray(calibration['distortion'][camera], dtype=np.float64)
        if model == 'opencv_fisheye':
            normalized = cv2.fisheye.undistortPoints(pixels[:, None], intrinsic,
                                                    distortion[:4]).reshape(-1, 2)
        elif model == 'opencv_pinhole':
            criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-10)
            if hasattr(cv2, 'undistortPointsIter'):
                normalized = cv2.undistortPointsIter(pixels[:, None], intrinsic, distortion,
                                                     None, None, criteria).reshape(-1, 2)
            else:
                normalized = cv2.undistortPoints(pixels[:, None], intrinsic, distortion,
                                                 R=None, P=None, criteria=criteria).reshape(-1, 2)
        else:
            raise ValueError('unsupported observed camera model: '+str(model))
        rays = np.concatenate([normalized, np.ones((len(normalized), 1))], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True).clip(1e-12)
    return rays


def observed_ray_features(calibration):
    """Return[1152,12] in the native three-camera16x24 token ordering.

    Nominal bin centers are used because the compact calibration store does
    not retain per-image pre-pooling grid supports. They encode a spatial
    prior, not exact per-token scene depth or visibility.
    """
    ys, xs = np.meshgrid((np.arange(16)+.5)/16, (np.arange(24)+.5)/24, indexing='ij')
    fractions = np.stack([xs, ys], -1).reshape(-1, 2)
    lidar = np.asarray(calibration['lidar2ego'], dtype=np.float64)
    pieces = []
    for camera in range(3):
        height, width = calibration['original_image_hw'][camera]
        pixels = fractions * np.asarray([width, height])-.5
        rays = _camera_rays(pixels, calibration, camera)
        rotation = np.asarray(calibration['sensor2lidar_rotation'][camera], dtype=np.float64)
        translation = np.asarray(calibration['sensor2lidar_translation'][camera], dtype=np.float64)
        direction = rays @ rotation.T @ lidar[:3, :3].T
        origin = translation @ lidar[:3, :3].T + lidar[:3, 3]
        origins = np.broadcast_to(origin, direction.shape)
        # The range cap prevents the horizon from becoming a huge feature.
        downward = direction[:, 2] < -1e-6
        distance = np.divide(-origin[2], direction[:, 2],
                             out=np.zeros(len(direction)), where=downward)
        ground_valid = downward & (distance > 0.) & (distance <= 120.)
        ground_xy = np.where(ground_valid[:, None],
                             origin[:2] + distance[:, None]*direction[:, :2], 0.)
        moment = np.cross(origins, direction)
        pieces.append(np.concatenate([direction, origins/10., moment/10.,
                                      ground_xy/60., ground_valid[:, None]], -1))
    features = np.concatenate(pieces).astype(np.float32)
    if features.shape != (1152, DIM) or not np.isfinite(features).all():
        raise ValueError('nonfinite observed camera-ray features')
    return features


class ObservedRayStore:
    """Reuse existing observed calibration; cache small derived arrays only."""
    def __init__(self, root):
        from tools.qwen_drive_64.candidate_visual_cache import CalibrationStore
        self.calibration = CalibrationStore(root)

    @lru_cache(maxsize=8192)
    def get(self, token):
        return observed_ray_features(self.calibration.get(token))

    def batch(self, tokens, device):
        import torch
        return torch.from_numpy(np.stack([self.get(token) for token in tokens])).to(device)

    def close(self):
        self.get.cache_clear()
        self.calibration.close()
