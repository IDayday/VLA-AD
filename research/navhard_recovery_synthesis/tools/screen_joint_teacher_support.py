"""CPU-only coarse teacher-support screen before spending on rendering.

Uses the same independent native PDM proposal generator and reactive evaluator
as the full teacher search. Nine proposals are a lower-bound feasibility probe;
zero successes do not prove impossibility. No pixels, neural policy, trainable
targets, training admission, or official EPDMS claims are produced here.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import argparse
import concurrent.futures
import json
import time
import traceback
from pathlib import Path


def one(job):
    from joint_snapshot_scoring import build_context, evaluate_candidate, custom_safe_recovery_gate, SAMPLING
    from pdm_grid_pilot import PDMClosedPlanner, BatchIDMPolicy, SPEED, LATERAL, GRID, COARSE
    from qualify_joint_traffic import checks
    from worldengine_geometry import relative_poses

    started = time.monotonic()
    path = Path(job['world_path'])
    out = dict(job)
    try:
        world, scenario, processor, cache = build_context(path, path.parent / 'takeover_world.pkl')
        inputs, initialization = processor._get_planner_inputs(scenario)
        planner = PDMClosedPlanner(SAMPLING, SAMPLING,
            BatchIDMPolicy(15., SPEED, 1., 1.5, 1.5, 3.), LATERAL[1:], 100.)
        planner.initialize(initialization)
        planner.compute_planner_trajectory(inputs)
        states = planner._generator._state_array
        assert states.shape == (35, 41, 11)
        poses = relative_poses(states[:, 5:41:5, :3], world.ego.rear_axle)
        records = []
        for index in COARSE:
            metrics, _, sequence = evaluate_candidate(world, cache, poses[index])
            physical = checks(sequence, scenario.map_api, world.initial,
                              getattr(world, 'traffic_controls', None))
            records.append({'grid_index': index, 'grid': GRID[index], 'metrics': metrics,
                            'passes_components': custom_safe_recovery_gate(metrics, physical),
                            'ego_collision_count': len(physical['ego_collision_instances']),
                            'metric_protocol_valid': physical['metric_protocol_valid']})
        out.update(status='completed_coarse_physics_screen', candidates=records,
                   coarse_candidates=len(records), feasible_coarse_count=sum(x['passes_components'] for x in records),
                   teacher_qualified=False, accepted_for_training=False)
    except Exception:
        out.update(status='failed', traceback=traceback.format_exc())
    out['wall_seconds'] = time.monotonic() - started
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--world-screen', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4, choices=[1, 2, 3, 4])
    args = parser.parse_args()
    source = json.loads(args.world_screen.read_text())
    assert source['test_data_used'] is False and source['training_accepted'] is False
    args.output.mkdir(exist_ok=False, parents=True)
    rows = source['rows']
    assert len(rows) <= 64
    summary = {'status': 'running', 'source': str(args.world_screen.resolve()), 'rows': [],
               'test_data_used': False, 'GPU_hours': 0, 'accepted_for_training': False,
               'scope': 'Coarse independent physics support; positive needs full exact-target teacher search and visual QA; zero is not impossibility.'}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, row) for row in rows]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            summary['rows'].append(result)
            token = result['source_token'] + '__' + result['condition']
            (args.output / (token + '.json')).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
            (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
            print(json.dumps({k: result.get(k) for k in ['source_token', 'condition', 'status', 'feasible_coarse_count', 'wall_seconds']}), flush=True)
    summary['status'] = 'completed_coarse_physics_screen'
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
