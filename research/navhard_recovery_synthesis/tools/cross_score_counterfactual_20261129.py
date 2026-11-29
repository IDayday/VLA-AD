"""Cross-score qualified targets on matched ego, differing traffic snapshots."""
import argparse
import json
from pathlib import Path

from joint_snapshot_scoring import (build_context, custom_safe_recovery_gate,
                                    ego_state_to_state_array, evaluate_candidate, np)
from qualify_joint_traffic import checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    assert len(manifest['variants']) >= 2
    contexts = {}
    targets = {}
    initial = None
    for variant in manifest['variants']:
        name = variant['name']
        assert name not in contexts
        world, scenario, _, cache = build_context(variant['worlds'], variant['checkpoint'])
        state = ego_state_to_state_array(world.ego)
        if initial is None:
            initial = state.copy()
        assert np.array_equal(initial, state), 'counterfactual ego initial states differ'
        contexts[name] = (world, scenario, cache)
        summary = json.loads(Path(variant['teacher_summary']).read_text())
        if summary.get('teacher_qualified'):
            path = Path(variant['teacher_summary']).parent / 'teacher.npz'
            with np.load(path, allow_pickle=False) as data:
                target = np.asarray(data['teacher_physical_frame'], dtype=np.float64)
            assert target.shape == (8, 3) and np.isfinite(target).all()
            targets[name] = target
    records = []
    for scenario_name, (world, scenario, cache) in contexts.items():
        for target_name, target in targets.items():
            metrics, _, sequence = evaluate_candidate(world, cache, target)
            physical = checks(sequence, scenario.map_api, world.initial, world.traffic_controls)
            passed = custom_safe_recovery_gate(metrics, physical)
            records.append({'scenario': scenario_name, 'target': target_name,
                            'passes_custom_gate': bool(passed), 'metrics': metrics,
                            'ego_overlap_frames': len(physical['ego_collision_instances'])})
    distances = {}
    for a in targets:
        for b in targets:
            distances[f'{a}__{b}'] = {
                'mean_xy_m': float(np.linalg.norm(targets[a][:, :2] - targets[b][:, :2], axis=1).mean()),
                'endpoint_xy_m': float(np.linalg.norm(targets[a][-1, :2] - targets[b][-1, :2])),
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = {'status': 'completed_cross_score', 'test_data_used': False,
              'accepted_for_training': False, 'source_manifest': str(args.manifest.resolve()),
              'qualified_targets': list(targets), 'records': records, 'trajectory_differences': distances,
              'scope': 'Same ego state and custom reactive simulator; offline grid-selected targets. '
                       'Not official NavHard, visual qualification, or proof of model improvement.'}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'qualified_targets': list(targets), 'comparisons': len(records)}))


if __name__ == '__main__':
    main()
