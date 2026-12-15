"""Compare ego-local execution geometry to the real global NAVSIM path on TRAIN."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np

from tracking_geometry import (
    COARSE_STEPS, NATIVE_DT, TASK, NativeExecution, TrackingLookup, activate_runtime,
    estimate_steering, load_vocabulary, wrap_heading,
)
from vlm_extract import policy_inputs, read_json
from vlm_prefix import observations

ROAD = Path('/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation')


def localize(global_poses, ego):
    origin = ego.rear_axle
    c, s = np.cos(origin.heading), np.sin(origin.heading)
    pose = np.asarray(global_poses[..., :3], dtype=np.float64).copy()
    pose[..., :2] = (pose[..., :2]-np.array([origin.x, origin.y])) @ np.array([[c, -s], [s, c]])
    pose[..., 2] = wrap_heading(pose[..., 2]-origin.heading)
    return pose


def errors(estimates, truth):
    delta = np.asarray(estimates, dtype=np.float64)-truth
    position = np.linalg.norm(delta[..., :2], axis=-1)
    heading = np.abs(wrap_heading(delta[..., 2]))
    return position, heading


def summary(values):
    return {name: float(value) for name, value in zip(('median', 'p95', 'p99', 'max'),
        np.quantile(values, [.5, .95, .99, 1.]))}


def candidate_pair_geometry(a):
    dx = a[:, None, COARSE_STEPS, :] - a[None, :, COARSE_STEPS, :]
    distance = np.linalg.norm(dx[..., :2], axis=-1).mean(-1)
    joint = np.sqrt((dx[..., :2]**2).sum(-1) + (3.089*wrap_heading(dx[..., 2]))**2).mean(-1)
    far = np.triu(np.ones(distance.shape, dtype=bool), 1)
    np.fill_diagonal(joint, np.inf)
    return distance, joint, far


def select_panel(raw, max_scenes, observed_cache=None):
    if observed_cache is not None:
        ids, aux = [], []
        for path in sorted(observed_cache.glob('rank-*/chunk-*/SHARD.json')):
            proof = read_json(path)
            if proof['split'] != 'TRAIN':
                raise ValueError(f'Only TRAIN cache observations can select this panel: {path}')
            ids.extend(proof['indices'])
            aux.append(np.load(path.parent/'aux.npy', allow_pickle=False)[:, 16:20])
        if not ids or len(set(ids)) != len(ids):
            raise ValueError('Missing or duplicate TRAIN observations for the stratified panel')
        values = np.concatenate(aux, axis=0)
        rows = [raw['rows'][raw['indices']['TRAIN'][i]] for i in ids]
        desired = [np.argsort(values[:,0]), np.argsort(-values[:,0]), np.argsort(values[:,2]),
                   np.argsort(-values[:,2]), np.argsort(np.abs(values[:,0]-.2))]
        streams = [iter(order) for order in desired]
        chosen, sessions = [], set()
        while len(chosen) < max_scenes:
            stream = streams[len(chosen) % len(streams)]
            index = next(i for i in stream if rows[i]['session'] not in sessions)
            row = rows[index]
            sessions.add(row['session'])
            chosen.append({**row, 'split': 'TRAIN'})
        observed = {'rows': len(ids), 'state_limits': np.stack([values.min(0), values.max(0)]).tolist(),
                    'outside_v_grid': int(((values[:,0] < -2) | (values[:,0] > 32)).sum()),
                    'outside_a_grid': int((np.abs(values[:,2]) > 6).sum())}
        return chosen, observed
    selected = defaultdict(list)
    for index in raw['indices']['TRAIN']:
        row = raw['rows'][index]
        selected[row['log_name']].append({**row, 'split': 'TRAIN'})
    log_names = sorted(selected)
    ranks = np.random.default_rng(20261202).choice(len(log_names), size=min(max_scenes, len(log_names)), replace=False)
    cases = [selected[log_names[rank]][len(selected[log_names[rank]])//2] for rank in ranks]
    return cases, None


def reference_global(poses, ego, interval):
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    native_sampling = TrajectorySampling(num_poses=40, interval_length=NATIVE_DT)
    source_sampling = TrajectorySampling(num_poses=poses.shape[-2], interval_length=interval)
    samples = np.stack([get_trajectory_as_array(transform_trajectory(Trajectory(p, source_sampling), ego),
                                                  native_sampling, ego.time_point) for p in poses])
    return localize(PDMSimulator(native_sampling).simulate_proposals(samples, ego)[:, 1:], ego)


def audit(version, output, scene_limit, table_path=None, observed_cache=None):
    sys.path.insert(0, str(TASK/'src/native'))
    from score import load_cache

    raw = read_json(ROAD/'resources/DATA.json')
    cases, selection_receipt = select_panel(raw, scene_limit, observed_cache)
    poses = load_vocabulary()
    random_candidates = np.random.default_rng(11223).choice(len(poses), 64, replace=False)
    extremes = np.concatenate((poses[:, -1, 0].argsort()[[0, -1]], poses[:, -1, 1].argsort()[[0, -1]],
                               np.argsort(np.abs(poses[:, -1, 2]))[[-1]]))
    ids = np.unique(np.r_[random_candidates, extremes])
    interval = .1
    if table_path is not None:
        lookup = TrackingLookup(table_path)
        interval = float(lookup.identity['command_dt_s'])
    else:
        lookup = None
    commands = np.asarray(poses[ids], dtype=np.float64)
    if interval == .5:
        commands = commands[:, COARSE_STEPS, :]
    engine = NativeExecution(commands, interval=interval)
    unmodified = NativeExecution(commands, interval=interval, profile_reuse=False)
    observed = []
    scene_outputs = []
    native_profile_error = None
    tracking_differences = defaultdict(list)
    for row in cases:
        token = row['token']
        path = Path(row['metric_cache']) if version == 'v1.1' else ROAD/'metric_cache_v2'/row['log_name']/'unknown'/token/'metric_cache.pkl'
        if not path.is_file():
            raise FileNotFoundError(path)
        ego = load_cache(path).ego_state
        _, states = policy_inputs(row)
        hist, _, aux = observations(states)
        vx, vy, ax, ay = map(float, aux[16:20])
        exact_dynamic = np.r_[ego.dynamic_car_state.rear_axle_velocity_2d.array, ego.dynamic_car_state.rear_axle_acceleration_2d.array]
        np.testing.assert_allclose([vx, vy, ax, ay], exact_dynamic, rtol=0, atol=1e-6)
        if ego.tire_steering_angle != 0.0:
            raise ValueError(f'Unexpected native initial steering for TRAIN token {token}')
        estimate = engine.run(vx, ax, vy=vy, ay=ay, vehicle=ego.car_footprint.vehicle_parameters)
        global_reference = reference_global(commands, ego, interval)
        baseline = commands if interval == .1 else np.asarray(poses[ids], dtype=np.float64)
        variants = {'ego_local_exact': estimate, 'nominal': baseline,
                    'history_steering': engine.run(vx, ax, steering=estimate_steering(hist))}
        if native_profile_error is None:
            native_profile_error = float(np.abs(estimate-unmodified.run(vx, ax, vy=vy, ay=ay)).max())
        if lookup is not None:
            variants['state_grid'] = lookup.query(vx, ax, ids=ids)
            variants['wrong_speed_grid'] = lookup.query(vx+3 if vx < 10 else vx-3, ax, ids=ids)
            variants['speed_grid_without_acceleration'] = lookup.query(vx, 0., ids=ids)
        result = {'token': token, 'log_id': row['log_name'], 'vx_mps': vx, 'vy_mps': vy, 'ax_mps2': ax, 'ay_mps2': ay,
                  'steering_from_history_rad': estimate_steering(hist), 'native_steering_rad': ego.tire_steering_angle}
        exact_pos, exact_head = errors(estimate, global_reference)
        if exact_pos.max() > .02 or exact_head.max() > .005:
            raise ValueError(f'Global native vs local native disagrees for {token}: {exact_pos.max()}, {exact_head.max()}')
        command_dist, command_joint, mask = candidate_pair_geometry(baseline)
        true_dist, true_joint, _ = candidate_pair_geometry(global_reference)
        top_native = np.argsort(true_joint, axis=-1)[:, :8]
        result['tracked_near_pairs_nominal_far'] = int(((true_dist <= .2) & (command_dist >= .5) & mask).sum())
        result['candidate_pairs'] = int(mask.sum())
        for name, prediction in variants.items():
            pos, head = errors(prediction, global_reference)
            _, joint, _ = candidate_pair_geometry(prediction)
            top = np.argsort(joint, axis=-1)[:, :8]
            overlap = np.mean([len(set(a)&set(b))/8 for a, b in zip(top_native, top, strict=True)])
            top_one = np.mean(top_native[:,0] == top[:,0])
            action, tick = np.unravel_index(pos.argmax(), pos.shape)
            result[name] = {'position_m': summary(pos), 'heading_rad': summary(head), 'endpoint_m': summary(pos[:, -1]),
                            'neighbor_recall_at_8': float(overlap), 'nearest_id_agreement': float(top_one),
                            'worst_position_candidate_id': int(ids[action]), 'worst_position_time_s': (int(tick)+1)*NATIVE_DT}
            tracking_differences[name].append((pos, head, overlap, top_one))
        observed.append([vx, vy, ax, ay]); scene_outputs.append(result)
        print(token, vx, ax, {k: round(result[k]['position_m']['p95'], 6) for k in variants}, flush=True)
    output_json = {'status': 'PASS', 'version': version, 'scene_limit': len(cases), 'sample_actions': len(ids),
                   'candidate_ids': ids.tolist(), 'native_profile_reuse_max_abs': native_profile_error,
                   'nominal_interval_s': interval, 'native_interval_s': NATIVE_DT, 'model_split': 'TRAIN',
                   'panel_selection': selection_receipt,
                   'velocity_acceleration_limits': np.stack([np.amin(observed, axis=0), np.amax(observed, axis=0)]).tolist(),
                   'scene_results': scene_outputs, 'overall': {name: {
                       'position_m': summary(np.stack([row[0] for row in values])),
                       'heading_rad': summary(np.stack([row[1] for row in values])),
                       'endpoint_m': summary(np.stack([row[0][:,-1] for row in values])),
                       'neighbor_recall_at_8': float(np.mean([row[2] for row in values])),
                       'nearest_id_agreement': float(np.mean([row[3] for row in values])),
                   } for name, values in tracking_differences.items()},
                   'total_tracked_near_pairs_nominal_far': sum(row['tracked_near_pairs_nominal_far'] for row in scene_outputs),
                   'total_candidate_pairs': sum(row['candidate_pairs'] for row in scene_outputs)}
    output.write_text(json.dumps(output_json, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', choices=('v1.1', 'v2.2'), required=True)
    parser.add_argument('--scenes', type=int, default=16)
    parser.add_argument('--table', type=Path)
    parser.add_argument('--observed-cache', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    activate_runtime(args.version, TASK/'cache/tracking-audit'/args.version)
    audit(args.version, args.output, args.scenes, args.table, args.observed_cache)
