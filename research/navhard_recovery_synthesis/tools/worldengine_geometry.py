"""Explicit transforms between original NAVSIM labels and rendered ego frames.

No future fields are inputs to rendering or the policy. The separate CPU teacher
builder may use future world traffic as privileged TRAIN supervision.
"""
import copy
import numpy as np
from pyquaternion import Quaternion


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def normalize(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def frame_pose(frame):
    pose = np.eye(4)
    pose[:3, :3] = Quaternion(frame['ego2global_rotation']).rotation_matrix
    pose[:3, 3] = frame['ego2global_translation']
    return pose


def world_annotations(frame):
    """Use the pinned NAVSIM planar projection, including the rear-axle origin."""
    anns = copy.deepcopy(frame['anns'])
    yaw = Quaternion(frame['ego2global_rotation']).yaw_pitch_roll[0]
    boxes = np.asarray(anns['gt_boxes'], dtype=np.float64).copy()
    velocity = np.asarray(anns['gt_velocity_3d'], dtype=np.float64).copy()
    boxes[:, :2] = boxes[:, :2] @ rotation(yaw).T + np.asarray(frame['ego2global_translation'][:2])
    boxes[:, 6] = normalize(boxes[:, 6] + yaw)
    velocity[:, :2] = velocity[:, :2] @ rotation(yaw).T
    return dict(anns, gt_boxes=boxes, gt_velocity_3d=velocity)


def reframe(source, pose, dynamic_state=None):
    """Preserve world actors and planar ego dynamics at a new actual 3D pose.

    NAVSIM obtains its planning heading from Quaternion.yaw_pitch_roll. We use
    that exact convention for the returned pose, recording the small difference
    from MTGS's atan2 heading rather than silently replacing either quantity.
    """
    out = copy.deepcopy(source)
    pose = np.asarray(pose, dtype=np.float64)
    q = Quaternion(matrix=pose[:3, :3])
    yaw = q.yaw_pitch_roll[0]
    old_yaw = Quaternion(source['ego2global_rotation']).yaw_pitch_roll[0]
    world = world_annotations(source)
    anns = copy.deepcopy(world)
    anns['gt_boxes'][:, :2] = (world['gt_boxes'][:, :2] - pose[:2, 3]) @ rotation(yaw)
    anns['gt_boxes'][:, 6] = normalize(world['gt_boxes'][:, 6] - yaw)
    anns['gt_velocity_3d'][:, :2] = world['gt_velocity_3d'][:, :2] @ rotation(yaw)
    if dynamic_state is None:
        dynamic_state = (np.asarray(source['ego_dynamic_state'], dtype=np.float64).reshape(2, 2)
                         @ rotation(old_yaw).T @ rotation(yaw)).reshape(4)
    out.update(ego2global_translation=pose[:3, 3].copy(), ego2global_rotation=q.elements,
               ego2global=pose.copy(), lidar2global=pose @ np.asarray(source['lidar2ego']),
               ego_dynamic_state=np.asarray(dynamic_state, dtype=np.float64), anns=anns, lidar_path='')
    can = np.asarray(out['can_bus']).copy()
    can[:3] = pose[:3, 3]
    can[3:7] = q.elements
    can[7:9] = out['ego_dynamic_state'][2:]
    can[10:12] = out['ego_dynamic_state'][:2]
    out['can_bus'] = can
    check = world_annotations(out)
    xy_error = float(np.max(np.abs(check['gt_boxes'][:, :2] - world['gt_boxes'][:, :2]), initial=0))
    yaw_error = float(np.max(np.abs(normalize(check['gt_boxes'][:, 6] - world['gt_boxes'][:, 6])), initial=0))
    velocity_error = float(np.max(np.abs(check['gt_velocity_3d'] - world['gt_velocity_3d']), initial=0))
    assert max(xy_error, yaw_error, velocity_error) < 1e-8
    return out, {'world_actor_xy_roundtrip_error_m': xy_error,
                 'world_actor_heading_roundtrip_error_rad': yaw_error,
                 'world_actor_velocity_roundtrip_error_mps': velocity_error}


def camera_transform(calibration):
    transform = np.eye(4)
    transform[:3, :3] = Quaternion(calibration['sensor2ego_rotation']).rotation_matrix
    transform[:3, 3] = calibration['sensor2ego_translation']
    return transform


def attach_rendered_sensors(frame, record):
    """Map the actual distorted output images and calibration to NAVSIM fields."""
    lidar2ego = np.asarray(frame['lidar2ego'])
    pose = frame_pose(frame)
    errors = []
    for name, cam in frame['cams'].items():
        # Missing/unrendered sensors are deliberately unreadable. A caller must
        # request exactly the four actually rendered cameras, history only.
        cam['data_path'] = '/unrendered-sensor/' + frame['token'] + '/' + name
        if name not in record['image_paths']:
            continue
        calibration = record['sensor_calibration'][name]
        cam2ego = camera_transform(calibration)
        cam2lidar = np.linalg.inv(lidar2ego) @ cam2ego
        cam.update(data_path=record['image_paths'][name],
                   sensor2lidar_rotation=cam2lidar[:3, :3],
                   sensor2lidar_translation=cam2lidar[:3, 3],
                   cam_intrinsic=np.asarray(calibration['intrinsic']),
                   distortion=np.asarray(calibration['distortion']))
        rebuilt = pose @ lidar2ego @ cam2lidar
        expected = np.asarray(record['rendered_ego2global']) @ cam2ego
        errors.append(float(np.max(np.abs(rebuilt - expected))))
    assert len(errors) == 4 and max(errors) < 1e-8
    return {'camera_world_transform_max_error': max(errors)}


def relative_poses(absolute, origin):
    out = np.asarray(absolute, dtype=np.float64).copy()
    out[..., :2] = (out[..., :2] - np.asarray([origin.x, origin.y])) @ rotation(origin.heading)
    out[..., 2] = normalize(out[..., 2] - origin.heading)
    return out
