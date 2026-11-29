"""V2 one-frame physical diagnostics of public VLA TRAIN predictions.

Imports only the V2 evaluator in this process. An oracle candidate is reported
solely for diagnosis; the deployed selection is the released scorer argmax.
"""
import argparse
import collections
import concurrent.futures as cf
import datetime
import json
import math
import pickle
import time
from pathlib import Path

from score_recovery import score_pool, score
from c1_data_contract import IDENTITY, load_input_manifest, keyed
import numpy as np

SAFETY = ['no_at_fault_collisions', 'drivable_area_compliance', 'driving_direction_compliance',
          'traffic_light_compliance', 'time_to_collision_within_bound']


def feasible(metrics):
    return all(metrics[k] >= 1 - 1e-8 for k in SAFETY) and metrics['ego_progress'] >= .5


def diagnose_one(job):
    row, prediction, output = job
    start = time.monotonic()
    assert all(row[k] == prediction[k] for k in IDENTITY)
    with np.load(prediction['prediction_path']) as data:
        proposals, selected, scores = data['proposals'], data['selected'], data['composite_scores']
        index = int(data['selected_index'])
    assert proposals.shape == (64, 8, 3) and selected.shape == (8, 3) and scores.shape == (64,)
    assert index == int(scores.argmax()) == prediction['selected_index']
    assert np.array_equal(selected, proposals[index])
    with Path(row['context_path']).open('rb') as f:
        cache = pickle.load(f)
    teacher = np.load(row['teacher_path'])['teacher']
    assert teacher.shape == (8, 3)
    metrics = score_pool(cache, np.concatenate([proposals, selected[None], teacher[None]]))
    selected_metric, teacher_metric = metrics[64:]
    scalar = score(cache, selected, False)
    scalar_error = max(abs(selected_metric[k] - scalar[k]) for k in selected_metric)
    assert scalar_error < 1e-7
    selection_error = max(abs(selected_metric[k] - metrics[index][k]) for k in selected_metric)
    assert selection_error < 1e-7 and feasible(teacher_metric)
    good = [i for i, m in enumerate(metrics[:64]) if feasible(m)]
    oracle = max(good, key=lambda i: metrics[i]['pdm_score']) if good else None
    selected_ok = feasible(selected_metric)
    category = ('passes_current_recovery_gate' if selected_ok else
                'scorer_selection_failure' if good else 'candidate_coverage_failure')
    item = {k: row[k] for k in IDENTITY}
    item.update(lateral_offset_m=row['lateral_offset_m'], category=category,
                selected_passes=selected_ok, feasible_candidate_count=len(good), candidate_count=64,
                selected_index=index, selected_metrics=selected_metric, teacher_metrics=teacher_metric,
                selected_failing_safety_components=[k for k in SAFETY if selected_metric[k] < 1 - 1e-8],
                selected_low_progress=selected_metric['ego_progress'] < .5,
                teacher_minus_selected_score=teacher_metric['pdm_score'] - selected_metric['pdm_score'],
                best_feasible_candidate_index=oracle,
                best_feasible_candidate_metrics=metrics[oracle] if oracle is not None else None,
                all_candidate_metrics=metrics[:64], scalar_native_max_error=scalar_error,
                selected_equals_argmax_candidate_metric_max_error=selection_error,
                seconds=time.monotonic() - start)
    assert all(math.isfinite(v) for m in metrics for v in m.values())
    (Path(output) / (row['key'] + '.json')).write_text(json.dumps(item, indent=2, allow_nan=False) + '\n')
    return {k: v for k, v in item.items() if k != 'all_candidate_metrics'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--predictions-summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    manifest = load_input_manifest(args.manifest)
    predictions = json.loads(args.predictions_summary.read_text())
    assert predictions['schema'] == 'chainflow_train_acquisition_predictions_v1'
    assert predictions['status'] == 'passed' and predictions['optimizer_updates'] == 0
    assert predictions['test_data_used'] is False
    assert Path(predictions['source_manifest']).resolve() == args.manifest.resolve()
    rows, inferred = keyed(manifest['records']), keyed(predictions['records'])
    assert rows.keys() == inferred.keys()
    jobs = [(rows[k], inferred[k], str(args.output)) for k in sorted(rows)]
    with cf.ProcessPoolExecutor(max_workers=args.workers) as executor:
        records = list(executor.map(diagnose_one, jobs))
    controls = []
    for scene_id in sorted({r['scene_id'] for r in records}):
        cohort = [r for r in records if r['scene_id'] == scene_id]
        real = next(r for r in cohort if r['source_kind'] == 'source_real')
        zero = next(r for r in cohort if r['source_kind'] == 'zero_render')
        controls.append({'scene_id': scene_id, 'real_passes': real['selected_passes'],
                         'zero_passes': zero['selected_passes'],
                         'zero_minus_real_score': zero['selected_metrics']['pdm_score'] - real['selected_metrics']['pdm_score']})
    report = {'schema': 'chainflow_train_recovery_diagnostic_v1', 'status': 'passed',
              'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'source_manifest': str(args.manifest.resolve()), 'predictions_summary': str(args.predictions_summary.resolve()),
              'category_counts': dict(collections.Counter(r['category'] for r in records)),
              'shifted_category_counts': dict(collections.Counter(r['category'] for r in records if r['source_kind'] == 'shifted_render')),
              'controls': controls, 'records': records, 'test_data_used': False,
              'optimizer_updates': 0, 'GPU_hours': 0, 'human_penalty_filter': False,
              'wall_seconds': time.monotonic() - start,
              'scope': '13 previously qualified TRAIN static-world states; v2 one-frame log replay diagnostics, not official EPDMS or recovery efficacy',
              'limitations': ['3 parents/2 sessions; no generalization claim.',
                              'Best candidate uses ground-truth future only for diagnosis/acquisition, never deployment.',
                              'Current cohort was synthesized before VLA scoring; next acquisition must use measured VLA weaknesses.',
                              'Reactive traffic requires per-candidate rollout, not this batched log-replay score.']}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: report[k] for k in ['status', 'category_counts', 'shifted_category_counts', 'controls', 'wall_seconds']}))


if __name__ == '__main__':
    main()
