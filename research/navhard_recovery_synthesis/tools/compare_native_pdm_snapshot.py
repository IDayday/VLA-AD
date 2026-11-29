"""Compare native PDM output and frozen references on one saved joint snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from joint_snapshot_scoring import (SAMPLING, build_context, evaluate_candidate,
    custom_safe_recovery_gate, rebase_local_poses)
from navsim.evaluate.pdm_score import get_trajectory_as_array
from pdm_grid_pilot import PDMClosedPlanner, BatchIDMPolicy, SPEED, LATERAL
from qualify_joint_traffic import checks
from worldengine_geometry import relative_poses


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--teacher', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--pins', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    teacher = json.loads(a.teacher.read_text())
    prediction = json.loads(a.predictions.read_text())
    paths = [a.teacher, a.predictions, Path(teacher['worlds']), Path(teacher['checkpoint']),
             Path(teacher['teacher_path']), Path(prediction['prediction_path'])]
    pins = json.loads(a.pins.read_text())
    assert set(pins) == {str(p.resolve()) for p in paths}
    for path in paths:
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(block)
        assert h.hexdigest() == pins[str(path.resolve())]
    assert teacher['teacher_qualified'] and not teacher['test_data_used']
    assert prediction['status'] == 'passed' and not prediction['test_data_used']
    assert prediction['schema'] == 'chainflow_joint_state_prediction_v1' and prediction['optimizer_updates'] == 0
    assert prediction.get('ego_dynamics_contract_version') == 2 and prediction['input_ego_dynamics_contract_valid']
    assert Path(teacher['observation']).resolve() == Path(prediction['source_observation']).resolve()
    world, scenario, processor, cache = build_context(teacher['worlds'], teacher['checkpoint'])
    inputs, initialization = processor._get_planner_inputs(scenario)
    planner = PDMClosedPlanner(SAMPLING, SAMPLING,
        BatchIDMPolicy(15., SPEED, 1., 1.5, 1.5, 3.), LATERAL[1:], 100.)
    planner.initialize(initialization)
    trajectory = planner.compute_planner_trajectory(inputs)
    # Avoid get_trajectory_as_array's silent endpoint clamping.
    assert trajectory.start_time.time_us <= world.ego.time_point.time_us
    assert trajectory.end_time.time_us >= world.ego.time_point.time_us + 4_000_000
    absolute = get_trajectory_as_array(trajectory, SAMPLING, world.ego.time_point)
    assert absolute.shape == (41, 11) and np.isfinite(absolute).all()
    origin = list(world.ego.rear_axle.serialize())
    pdm = relative_poses(absolute[5:41:5, :3], world.ego.rear_axle)
    with np.load(prediction['prediction_path']) as x:
        idx = int(x['selected_index'])
        assert idx == prediction['selected_index'] == int(x['composite_scores'].argmax())
        assert np.array_equal(x['selected'], x['proposals'][idx])
        chainflow = rebase_local_poses(x['selected'], prediction['native_observation_xy_heading'], origin)
    with np.load(teacher['teacher_path']) as x:
        grid_teacher = np.array(x['teacher_physical_frame'])
    candidates = {'pdm_closed_native':pdm, 'chainflow_native_selected':chainflow,
                  'pdm_grid_reactive_teacher':grid_teacher}
    records = {}
    for name, poses in candidates.items():
        assert poses.shape == (8, 3) and np.isfinite(poses).all()
        metrics, simulated, sequence = evaluate_candidate(world, cache, poses)
        physical = checks(sequence, scenario.map_api, world.initial, getattr(world, 'traffic_controls', None))
        records[name] = {'metrics':metrics, 'custom_safe_recovery_gate':custom_safe_recovery_gate(metrics, physical),
            'geometric_ego_overlap_instances':len(physical['ego_collision_instances']),
            'metric_protocol_valid':physical['metric_protocol_valid'],
            'signal_assumption_passed':physical['signal_assumption_passed']}
        np.savez_compressed(a.output / f'{name}.npz', local_poses=poses, executed=simulated)
        (a.output / f'{name}_world.json').write_text(json.dumps(sequence) + '\n')
    assert records['pdm_grid_reactive_teacher']['metrics'] == teacher['target_replay_metrics']
    repeated, _, _ = evaluate_candidate(world, cache, pdm)
    assert repeated == records['pdm_closed_native']['metrics']
    summary = {'status':'passed_engineering_comparison', 'test_data_used':False,
        'accepted_for_training':False, 'optimizer_updates':0, 'GPU_hours':0,
        'worlds':teacher['worlds'], 'checkpoint':teacher['checkpoint'],
        'teacher_summary':str(a.teacher.resolve()), 'prediction_summary':str(a.predictions.resolve()),
        'horizon_seconds':4, 'output_frequency_hz':2, 'replay_frequency_hz':10,
        'planner_information':'PDM native uses privileged mapped route and simulated tracked-actor state; ChainFlow uses images and ego features',
        'method_distinction':'PDM native selects internally from its 35 configured proposals, then 2 Hz resampled and replayed with the common LQR; no continuous replanning. Reactive PDM-grid teacher is an offline oracle selected after scoring reactive futures, not an online planner. This is not the cached default 15-grid reference planner.',
        'pinned_inputs_sha256':pins,
        'pdm_native_candidate_configuration':{'speed_limit_fractions':SPEED,'lateral_offsets_m':LATERAL,'map_radius_m':100},
        'normalization_reference_scope':cache._normalization_reference_scope,
        'native_normalized_metric_scope_valid':cache._normalization_reference_scope['valid_for_declared_protocol'],
        'pdm_native_repeat_metrics_equal':True, 'records':records,
        'wall_seconds':time.monotonic()-start,
        'scope':'single TRAIN scene, outcome-informed snapshot, source-status pseudo-simulation; not official NavHard, causally valid rendering, train-qualified labels, general planner ranking or unbiased test'}
    (a.output / 'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__': main()
