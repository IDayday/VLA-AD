"""CPU conversion and independent teacher qualification for new rendered data."""
import argparse
import copy
import json
import pickle
import time
import traceback
from pathlib import Path

from qualify_geometry import (ROOT, SAMPLING, Scene, SensorConfig, NavSimScenario,
                              MetricCacheProcessor, SceneFrameType, score, PDMSimulator)
from score_recovery import score_pool
from label_fpd_cache import SAFETY, atomic_json
from pdm_grid_pilot import GRID, LATERAL, SPEED, PDMClosedPlanner, BatchIDMPolicy
from worldengine_geometry import (reframe, attach_rendered_sensors, relative_poses,
                                  world_annotations, normalize)
from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
from navsim.common.dataclasses import Trajectory
from pyquaternion import Quaternion
import numpy as np


def build_cache(frames):
    scene = Scene.from_scene_dict_list(frames, Path('/unused'), 4, 8, SensorConfig.build_no_sensors())
    scenario = NavSimScenario(scene, '/mnt/navsim/maps', 'nuplan-maps-v1.0')
    processor = MetricCacheProcessor(None, False, SAMPLING)
    cache = processor.compute_metric_cache(scenario)
    cache.scene_type = SceneFrameType.SYNTHETIC
    cache.human_trajectory = None
    return scene, scenario, processor, cache


def passes(metrics):
    return all(metrics[key] >= 1 - 1e-8 for key in SAFETY) and metrics['ego_progress'] >= 0.5


def qualified_teacher(cache, scenario, processor):
    inputs, initialization = processor._get_planner_inputs(scenario)
    planner = PDMClosedPlanner(SAMPLING, SAMPLING, BatchIDMPolicy(15., SPEED, 1., 1.5, 1.5, 3.), LATERAL[1:], 100.)
    planner.initialize(initialization)
    planner.compute_planner_trajectory(inputs)
    states = planner._generator._state_array
    assert states.shape == (35, 41, 11)
    targets = relative_poses(states[:, 5:41:5, :3], cache.ego_state.rear_axle)
    grid_metrics = score_pool(cache, targets)
    feasible = [i for i, metrics in enumerate(grid_metrics) if passes(metrics)]
    order = sorted(feasible, key=lambda i: (-grid_metrics[i]['pdm_score'], i))
    attempts = []
    for i in order:
        desired = get_trajectory_as_array(transform_trajectory(Trajectory(targets[i]), cache.ego_state),
                                          SAMPLING, cache.ego_state.time_point)
        simulated = PDMSimulator(SAMPLING).simulate_proposals(desired[None], cache.ego_state)[0]
        teacher = relative_poses(simulated[5:41:5, :3], cache.ego_state.rear_axle)
        replay = score(cache, teacher, False)
        reactive = score(cache, teacher, True)
        attempts.append({'grid_index': i, 'replay': replay, 'reactive_IDM': reactive})
        if passes(replay) and passes(reactive):
            return teacher, simulated, {'selected_grid_index': i, 'grid': GRID, 'grid_metrics': grid_metrics,
                                        'finite_grid_feasible_fraction': len(feasible) / len(GRID),
                                        'teacher_attempts': attempts, 'teacher_replay': replay,
                                        'teacher_reactive_IDM': reactive,
                                        'teacher_source': 'Independent PDM control grid then native LQR/bicycle rollout; future traffic privileged TRAIN supervision only'}
    return None, None, {'grid': GRID, 'grid_metrics': grid_metrics,
                        'finite_grid_feasible_fraction': len(feasible) / len(GRID), 'teacher_attempts': attempts}


def one(records, output):
    records = sorted(records, key=lambda row: row['history_index'])
    assert [r['history_index'] for r in records] == [0, 1, 2, 3]
    row = records[0]
    sid, condition = row['scene_id'], row['condition']
    key = sid + '__' + condition
    directory = output / key
    directory.mkdir()
    source = pickle.load(open(row['source_path'], 'rb'))
    originals = [source['metadata']['openscene_data_infos_dict'][token]
                 for token in source['metadata']['nuplan_lidar_pc_tokens'][:12]]
    assert len(originals) == 12
    frames, checks = [], []
    for i, original in enumerate(originals):
        if i < 4:
            record = records[i]
            assert original['token'] == record['source_token'] and original['timestamp'] == record['timestamp']
            frame, check = reframe(original, record['rendered_ego2global'])
            frame['token'] = original['token'] + '__new_' + condition
            check.update(attach_rendered_sensors(frame, record))
            # New renderer requests are projected from exactly the same world
            # annotations used here. Inspect actual moving-asset output too.
            world = world_annotations(frame)
            actor_errors = []
            for token, pose in record['actual_dynamic_actor_poses'].items():
                j = world['track_tokens'].index(token)
                pose = np.asarray(pose)
                xy = float(np.max(np.abs(pose[:2, 3] - world['gt_boxes'][j, :2])))
                heading = abs(float(normalize(np.arctan2(pose[1, 0], pose[0, 0]) - world['gt_boxes'][j, 6])))
                assert max(xy, heading) < 1e-6
                actor_errors.append({'token': token, 'xy_error_m': xy, 'planar_heading_error_rad': heading})
            check['actual_dynamic_actor_errors'] = actor_errors
            check['effective_heading_minus_requested_rad'] = float(normalize(Quaternion(frame['ego2global_rotation']).yaw_pitch_roll[0] - record['requested_ego_xy_heading'][2]))
            checks.append(check)
        else:
            frame = copy.deepcopy(original)
            frame['lidar_path'] = ''
            frame['token'] = original['token'] + '__new_' + condition
            for name, camera in frame['cams'].items():
                camera['data_path'] = '/unrendered-future/' + frame['token'] + '/' + name
        frame['scene_token'] = key
        # Preserve the source log/session identity for splits; new token marks
        # the synthetic sample. Source provenance is stored separately as well.
        frames.append(frame)
    time_error = max(abs(f['timestamp'] - frames[3]['timestamp'] - (i - 3) * 500000)
                     for i, f in enumerate(frames))
    assert time_error <= 50000
    scene, scenario, processor, cache = build_cache(frames)
    initial_box = cache.ego_state.car_footprint.oriented_box.geometry
    overlaps = [a.track_token for a in cache.current_tracked_objects[0].tracked_objects.tracked_objects
                if a.box.geometry.intersects(initial_box)]
    result = {'status': 'passed', 'key': key, 'scene_id': sid, 'condition': condition,
              'lateral_offset_m': row['lateral_offset_m'], 'parent_session': row['parent_session'],
              'research_split': 'train', 'newly_rendered': True, 'source_path': row['source_path'],
              'checks': checks, 'initial_overlap_track_tokens': overlaps,
              'accepted_for_training': False, 'metadata_teacher_qualified': False, 'test_data_used': False,
              'remaining_training_gates': ['independent_visual_runtime_review', 'causal_feature_input_check'],
              'timestamp_max_native_grid_difference_us': int(time_error),
              'time_convention': 'Exact source timestamps for rendered history; native NAVSIM uses 0.5s frame grid for future targets/traffic interpolation, original timestamp deviations are retained and bounded',
              'input_scope': 'Only four history frames and four rendered cameras; future sensors deliberately unreadable',
              'heading_convention': 'Full actual renderer body pose stored; native NAVSIM Quaternion yaw for planar status and all local coordinates; effective deviation retained',
              'physical_scope': 'Simulated teacher with log-replay/IDM components, not true closed-loop driving'}
    if any(record.get('calibration_library_frame_skipped') for record in records):
        result['rejection_reason'] = 'native_nearest_calibration_frame_marked_skipped'
    elif overlaps:
        result['rejection_reason'] = 'initial_actor_overlap'
    else:
        teacher, simulated, evidence = qualified_teacher(cache, scenario, processor)
        result.update(evidence)
        if teacher is None:
            result['rejection_reason'] = 'no_independent_teacher_passing_both_raw_safety_and_progress'
        else:
            reference = get_trajectory_as_array(cache.trajectory, SAMPLING, cache.ego_state.time_point)
            for i, state in enumerate(simulated[5:41:5], start=4):
                pose = np.eye(4)
                pose[:3, :3] = Quaternion(axis=[0, 0, 1], angle=state[2]).rotation_matrix
                pose[:2, 3] = state[:2]
                pose[2, 3] = frames[3]['ego2global_translation'][2]
                frame, check = reframe(originals[i], pose, state[3:7])
                # Future ego rollout is a supervision container, not a rendered
                # image. Preserve original world traffic, route, and signals.
                frame.update(token=frames[i]['token'], scene_token=key)
                for name, camera in frame['cams'].items():
                    camera['data_path'] = '/unrendered-future/' + frame['token'] + '/' + name
                frames[i] = frame
                checks.append(check)
            rebuilt_scene, _, _, rebuilt = build_cache(frames)
            target = rebuilt_scene.get_future_trajectory(8).poses
            assert np.max(np.abs(target - teacher)) < 1e-7
            new_reference = get_trajectory_as_array(rebuilt.trajectory, SAMPLING, rebuilt.ego_state.time_point)
            assert np.max(np.abs(reference - new_reference)) < 1e-7
            rebuilt_metrics = score(rebuilt, target, False)
            discrepancy = max(abs(rebuilt_metrics[k] - result['teacher_replay'][k]) for k in rebuilt_metrics)
            assert discrepancy < 1e-7
            rebuilt_reactive = score(rebuilt, target, True)
            reactive_discrepancy = max(abs(rebuilt_reactive[k] - result['teacher_reactive_IDM'][k]) for k in rebuilt_reactive)
            assert reactive_discrepancy < 1e-7
            with (directory / 'frames.pkl').open('wb') as f:
                pickle.dump(frames, f)
            with (directory / 'metric_cache.pkl').open('wb') as f:
                pickle.dump(rebuilt, f)
            np.savez_compressed(directory / 'teacher.npz', teacher=target, teacher_rollout_10hz=simulated)
            result.update(metadata_teacher_qualified=True, metadata_path=str(directory / 'frames.pkl'),
                          context_path=str(directory / 'metric_cache.pkl'), teacher_path=str(directory / 'teacher.npz'),
                          teacher_metadata_roundtrip_error=float(np.max(np.abs(target - teacher))),
                          fixed_reference_roundtrip_error=float(np.max(np.abs(reference - new_reference))),
                          score_roundtrip_error=discrepancy,
                          reactive_score_roundtrip_error=reactive_discrepancy)
    atomic_json(directory / 'qualification.json', result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--render-summary', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    report = json.loads(args.render_summary.read_text())
    assert report['status'] == 'rendered_pending_metadata_teacher_visual_qualification'
    args.output.mkdir(parents=True, exist_ok=False)
    groups = {}
    for row in report['records']:
        assert row['research_split'] == 'train'
        groups.setdefault((row['scene_id'], row['condition']), []).append(row)
    start = time.monotonic()
    results = []
    for key, records in groups.items():
        try:
            result = one(records, args.output)
        except Exception:
            result = {'status': 'failed', 'key': '__'.join(key), 'traceback': traceback.format_exc(), 'accepted_for_training': False}
        results.append(result)
        print(json.dumps({k: result[k] for k in ['key', 'status', 'accepted_for_training']}), flush=True)
    failures = [r['key'] for r in results if r['status'] != 'passed']
    atomic_json(args.output / 'summary.json', {'status': 'passed' if not failures else 'failed',
                'records': results, 'failures': failures, 'source_render_summary': str(args.render_summary),
                'gpu_hours': 0, 'test_data_used': False, 'seconds': time.monotonic() - start})
    assert not failures, failures


if __name__ == '__main__':
    main()
