"""Convert a rendered joint-world takeover history to causal model inputs.

This does not create a teacher, future targets, or accepted training data. The
planar actor labels are the simulated world, not the original logged traffic.
"""
import argparse
import copy
import json
import pickle
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion
from worldengine_geometry import attach_rendered_sensors, reframe, rotation, normalize, world_annotations

KINDS = {'VEHICLE': 'vehicle', 'PEDESTRIAN': 'pedestrian', 'BICYCLE': 'bicycle',
         'TRAFFIC_CONE': 'traffic_cone', 'BARRIER': 'barrier', 'CZONE_SIGN': 'czone_sign',
         'GENERIC_OBJECT': 'generic_object'}


def build_frame(template, world, render, cameras, key):
    pose = np.asarray(render['actual_poses']['ego']['pose'])
    native_yaw = Quaternion(matrix=pose[:3, :3]).yaw_pitch_roll[0]
    state = np.asarray(world['ego_rear_axle_state'])
    # PDM's bicycle state stores BODY-frame ego velocity/acceleration, unlike
    # the world-frame tracked-object velocities below. Change only the small
    # heading-basis difference between physics and the native rendered pose.
    dynamic = (state[3:7].reshape(2, 2) @ rotation(native_yaw - state[2])).reshape(4)
    frame, _ = reframe(template, pose, dynamic_state=dynamic)
    frame.update(timestamp=world['timestamp_us'], token=key + f"__step{world['step']}",
                 scene_token=key, lidar_path='')
    frame['sample_prev'] = None
    frame['sample_next'] = None
    actors = world['actors']
    count = len(actors)
    boxes = np.zeros((count, 7), dtype=np.float64)
    velocity = np.zeros((count, 3), dtype=np.float64)
    for i, actor in enumerate(actors):
        center = np.asarray(actor['center_xy_heading'])
        boxes[i, :2] = (center[:2] - pose[:2, 3]) @ rotation(native_yaw)
        boxes[i, 3:6] = actor['length_width_height']
        boxes[i, 6] = normalize(center[2] - native_yaw)
        velocity[i, :2] = np.asarray(actor['velocity_xy']) @ rotation(native_yaw)
    frame['anns'] = {'gt_boxes': boxes, 'gt_names': np.asarray([KINDS[a['kind']] for a in actors]),
                     'gt_velocity_3d': velocity,
                     'instance_tokens': [a['track_token'] for a in actors],
                     'track_tokens': [a['track_token'] for a in actors]}
    rebuilt = world_annotations(frame)
    errors = []
    for i, actor in enumerate(actors):
        expected = np.asarray(actor['center_xy_heading'])
        errors += [float(np.max(np.abs(rebuilt['gt_boxes'][i, :2] - expected[:2]))),
                   abs(float(normalize(rebuilt['gt_boxes'][i, 6] - expected[2]))),
                   float(np.max(np.abs(rebuilt['gt_velocity_3d'][i, :2] - actor['velocity_xy'])))]
    assert max(errors, default=0.) < 1e-8
    sensor_check = attach_rendered_sensors(frame, {
        'image_paths': render['image_paths'], 'sensor_calibration': cameras,
        'rendered_ego2global': pose})
    return frame, {'step': world['step'], 'actor_count': count,
                   'planar_actor_roundtrip_max_error': max(errors, default=0.),
                   **sensor_check}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--render-summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.render_summary.read_text())
    assert report['status'] == 'rendered_pending_visual_teacher_model_qualification'
    assert report['test_data_used'] is False and report['accepted_for_training'] is False
    world_report = json.loads(Path(report['world_source']).read_text())
    row = world_report['source_row']
    assert row['research_split'] == 'train' and row['official_navtrain_membership']
    with Path(row['path']).open('rb') as stream:
        scene = pickle.load(stream)
    with Path(row['source_log_path']).open('rb') as stream:
        source = pickle.load(stream)
    current = row['source_current_index']
    assert source[current]['token'] == row['source_train_token']
    takeover = world_report.get('takeover_step', 40)
    assert report.get('takeover_step', 40) == takeover
    condition = report.get('takeover_condition', 'takeover_t4')
    key = world_report.get('state_id',row['scene_id']) + '__joint_' + condition
    records = sorted((r for r in report['records'] if r['condition'] == condition),
                     key=lambda r: r['history_index'])
    assert [r['step'] for r in records] == list(range(takeover - 15, takeover + 1, 5))
    sequence = world_report['branches']['route_follow']['world']
    frames, checks = [], []
    for record in records:
        step = record['step']
        world = sequence[step]
        assert world['timestamp_us'] == record['timestamp_us']
        assert all(Path(p).is_file() for p in record['image_paths'].values())
        template = copy.deepcopy(source[current + step // 5])
        assert abs(template['timestamp'] - world['timestamp_us']) <= 50000
        frame, check = build_frame(template, world, record, scene['cameras'], key)
        frames.append(frame); checks.append(check)
    assert len(frames) == 4 and np.array_equal(np.diff([f['timestamp'] for f in frames]), [500000] * 3)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = args.output / 'history_frames.pkl'
    with metadata.open('wb') as stream:
        pickle.dump(frames, stream)
    summary = {'status': 'diagnostic_observation_built_pending_causal_feature_check',
               'key': key, 'source_train_token': row['source_train_token'],
               'noise_token': row['source_train_token'], 'parent_session': row['parent_session'],
               'research_split': 'train', 'official_navtrain_membership': True,
               'source_render_summary': str(args.render_summary.resolve()),
               'world_source': report['world_source'], 'metadata_path': str(metadata.resolve()),
               'sensor_root': '/unused', 'history_count': 4, 'future_count': 0,
               'takeover_step': takeover, 'current_model_used_for_prefix': world_report.get('current_model_used', False),
               'ego_dynamics_contract_version': 2,
               'ego_dynamics_convention': 'PDM BODY-frame velocity/acceleration rebased only by native-render minus physics heading',
               'teacher_created': False, 'accepted_for_training': False, 'test_data_used': False,
               'checks': checks, 'complete_actor_visual_consistency_qualified': False,
               'annotation_scope': 'Exact simulated planar actor XY/yaw/velocity/box dimensions; z unused/zero, no 3D ground-truth claim.',
               'scope': 'Causal takeover observation only. No training approval, teacher, recovery result, or completed model-conditioned loop.'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
