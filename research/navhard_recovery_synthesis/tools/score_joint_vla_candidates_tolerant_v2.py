"""Score actual VLA candidates with a fresh reactive continuation per candidate."""
import argparse
import collections
import json
import time
from pathlib import Path

from joint_snapshot_scoring import (build_context, evaluate_candidate, rebase_local_poses, SAFETY, np,
                                    custom_safe_recovery_gate)
from qualify_joint_traffic import checks


def feasible(metrics):
    return all(metrics[k] >= 1 - 1e-8 for k in SAFETY) and metrics['ego_progress'] >= .5


def compare_teacher_replay(current, expected):
    """Permit sub-nanounit float noise without changing any safety decision."""
    assert set(current)==set(expected)
    exact=list(SAFETY)+['lane_keeping','history_comfort','multiplicative_metrics_prod']
    for k in exact: assert current[k]==expected[k], f'discrete safety metric changed: {k}'
    differences={}
    for k in current:
        assert np.isfinite(current[k]) and np.isfinite(expected[k]), f'nonfinite metric: {k}'
        differences[k]=abs(float(current[k])-float(expected[k]))
        assert differences[k]<=1e-9, f'teacher metric changed beyond tolerance: {k}'
    assert feasible(current)==feasible(expected), 'feasibility threshold changed'
    return {'absolute_tolerance':1e-9,'maximum_absolute_difference':max(differences.values()),
            'exact_metrics':exact,'all_metric_differences':differences}


def classify_world_scope(records, selected_index):
    # Empty light-control propagation is qualified only on signal-free paths.
    # An out-of-scope candidate is UNKNOWN, not a proven negative trajectory.
    for record in records:
        record['physical_component_metric_scope_valid'] = record['signal_assumption_passed']
        record['components_valid_for_declared_protocol'] = record.get('metric_protocol_valid',record['signal_assumption_passed'])
        record['native_component_metric_scope_valid'] = (record['components_valid_for_declared_protocol']
                                                        and record['native_normalized_metric_scope_valid'])
    qualified = [r for r in records if r['components_valid_for_declared_protocol']]
    good = [r for r in qualified if r['passes_custom_safe_recovery_components']]
    selected = records[selected_index]
    if not selected['components_valid_for_declared_protocol']:
        category = 'selected_trajectory_outside_qualified_world_scope'
    elif selected['passes_custom_safe_recovery_components']:
        category = 'passes_custom_safe_recovery_components'
    elif good:
        category = 'scorer_selection_failure'
    elif len(qualified) == len(records):
        category = 'candidate_coverage_failure'
    else:
        category = 'candidate_coverage_unresolved_incomplete_valid_evaluation'
    return {'category': category, 'qualified_candidate_count': len(qualified),
        'out_of_scope_candidate_count': len(records) - len(qualified),
        'feasible_candidate_count': len(good),
        'approximate_components_feasible_count_including_out_of_scope': sum(r['passes_safety_progress_components'] for r in records),
        'selected_native_components_valid': selected['native_component_metric_scope_valid'],
        'selected_physical_components_valid': selected['physical_component_metric_scope_valid'],
        'selected_declared_protocol_components_valid': selected['components_valid_for_declared_protocol'],
        'candidate_coverage_rule': 'custom_safe_recovery_gate; native normalized progress/PDM excluded',
        'candidate_coverage_conclusion': ('fully_qualified' if len(qualified) == len(records) else 'unresolved_due_to_out_of_scope_candidates'),
        'best_feasible_candidate_index_diagnostic_only': min(good, key=lambda r: (-r['metrics']['raw_route_progress_m'],r['candidate_index']))['candidate_index'] if good else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions-summary', type=Path, required=True)
    parser.add_argument('--teacher-summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prediction = json.loads(args.predictions_summary.read_text())
    teacher = json.loads(args.teacher_summary.read_text())
    assert prediction['status'] == 'passed' and prediction['schema'] == 'chainflow_joint_state_prediction_v1'
    assert prediction['test_data_used'] is False and prediction['optimizer_updates'] == 0
    assert prediction.get('ego_dynamics_contract_version') == 2 and prediction['input_ego_dynamics_contract_valid']
    assert teacher['status'] in ['passed_snapshot_teacher_components', 'no_teacher_passing_current_components']
    assert teacher['test_data_used'] is False and teacher['accepted_for_training'] is False
    assert Path(prediction['source_observation']).resolve() == Path(teacher['observation']).resolve()
    world, scenario, _, cache = build_context(teacher['worlds'], teacher['checkpoint'])
    physical_origin = list(world.ego.rear_axle.serialize())
    native_origin = prediction['native_observation_xy_heading']
    with np.load(prediction['prediction_path']) as data:
        proposals, selected, scores = data['proposals'], data['selected'], data['composite_scores']
        selected_index = int(data['selected_index'])
    assert proposals.shape == (64, 8, 3) and scores.shape == (64,)
    assert selected_index == prediction['selected_index'] == int(scores.argmax())
    assert np.array_equal(selected, proposals[selected_index])
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    records = []
    for i, proposal in enumerate(proposals):
        physical = rebase_local_poses(proposal, native_origin, physical_origin)
        metrics, states, sequence = evaluate_candidate(world, cache, physical)
        physical_checks = checks(sequence, scenario.map_api, world.initial, getattr(world,'traffic_controls',None))
        world_passes = not physical_checks['ego_collision_instances'] and physical_checks['metric_protocol_valid']
        records.append({'candidate_index': i, 'metrics': metrics,
            'passes_safety_progress_components': feasible(metrics),
            'native_normalized_metric_scope_valid': cache._normalization_reference_scope['valid_for_declared_protocol'],
            'metric_protocol_valid': physical_checks['metric_protocol_valid'],
            'passes_custom_safe_recovery_components': custom_safe_recovery_gate(metrics, physical_checks),
            'passes_zero_collision_and_protocol_checks': world_passes,
            'passes_teacher_like_gate': custom_safe_recovery_gate(metrics, physical_checks),
            'ego_collision_instances': physical_checks['ego_collision_instances'],
            'signal_assumption_passed': physical_checks['signal_assumption_passed']})
        (args.output / f'candidate_{i:02d}_world.json').write_text(json.dumps(sequence) + '\n')
    physical_selected = rebase_local_poses(selected, native_origin, physical_origin)
    selected_metrics, _, _ = evaluate_candidate(world, cache, physical_selected)
    assert selected_metrics == records[selected_index]['metrics']
    teacher_metrics = None
    teacher_replay_comparison = None
    if teacher['teacher_qualified']:
        with np.load(teacher['teacher_path']) as data:
            target_physical = data['teacher_physical_frame']
        teacher_metrics, _, teacher_sequence = evaluate_candidate(world, cache, target_physical)
        teacher_replay_comparison = compare_teacher_replay(teacher_metrics, teacher['target_replay_metrics'])
        teacher_checks = checks(teacher_sequence, scenario.map_api, world.initial, getattr(world,'traffic_controls',None))
        assert teacher['target_replay_passes_components'] is True
        assert custom_safe_recovery_gate(teacher_metrics, teacher_checks) is True
        teacher_replay_comparison['independent_safety_gate_reproduced'] = True
    scope = classify_world_scope(records, selected_index)
    summary = {'schema': 'joint_snapshot_VLA_diagnostic_v1', 'status': 'passed',
        'prediction_summary': str(args.predictions_summary.resolve()),
        'teacher_summary': str(args.teacher_summary.resolve()), 'test_data_used': False,
        'GPU_hours': 0, 'optimizer_updates': 0, 'accepted_for_training': False,
        'complete_actor_visual_consistency_qualified': False, **scope,
        'selected_index': selected_index, 'selected_metrics': selected_metrics,
        'teacher_metrics': teacher_metrics, 'teacher_replay_comparison': teacher_replay_comparison, 'candidate_count': 64,
        'qualified_finite_grid_teacher_available': teacher['teacher_qualified'],
        'normalization_reference_scope': cache._normalization_reference_scope,
        'native_normalized_metric_scope_valid': cache._normalization_reference_scope['valid_for_declared_protocol'],
        'metric_protocol': cache._normalization_reference_scope['metric_protocol'],
        'complete_real_world_signal_truth_claimed': False,
        'zero_collision_protocol_qualified_candidate_count': sum(r['passes_zero_collision_and_protocol_checks'] for r in records),
        'teacher_like_feasible_count': sum(r['passes_teacher_like_gate'] for r in records),
        'selected_passes_teacher_like_gate': records[selected_index]['passes_teacher_like_gate'],
        'records': records, 'wall_seconds': time.monotonic() - start,
        'scope': 'VLA on actual new joint pixels plus same-snapshot per-candidate reactive components; not official EPDMS, quality acceptance, autonomous acquisition loop, or recovery training efficacy'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    main()
