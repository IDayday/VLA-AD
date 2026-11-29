"""Diagnose the released policy on already synthesized, qualified TRAIN states.

This reads native ground-truth simulator scores, not a policy's self-assigned
scores. It does not generate images, train, or claim an adaptive loop is complete.
"""
import argparse
import collections
import datetime
import json
import math
from pathlib import Path

from build_c1_pool import load_bundle, validate_payload
from c1_data_contract import file_ref, RELEASE_SHA256
from label_fpd_cache import SAFETY


def feasible(metric):
    return all(metric[h] >= 1 - 1e-8 for h in SAFETY) and metric['ego_progress'] >= .5


def diagnose(metrics):
    assert len(metrics) == 66
    assert all(math.isfinite(v) for m in metrics for v in m.values())
    candidates, selected, teacher = metrics[:64], metrics[64], metrics[65]
    assert feasible(teacher)
    good = [i for i, metric in enumerate(candidates) if feasible(metric)]
    oracle = max(good, key=lambda i: candidates[i]['pdm_score']) if good else None
    selected_ok = feasible(selected)
    category = ('passes_current_recovery_gate' if selected_ok else
                'selection_or_blending_failure' if good else 'candidate_coverage_failure')
    return {'category': category, 'selected_passes': selected_ok,
        'feasible_candidate_count': len(good), 'candidate_count': 64,
        'best_feasible_candidate_index': oracle,
        'selected_metrics': selected, 'teacher_metrics': teacher,
        'best_feasible_candidate_metrics': candidates[oracle] if oracle is not None else None,
        'selected_failing_safety_components': [h for h in SAFETY if selected[h] < 1 - 1e-8],
        'selected_low_progress': selected['ego_progress'] < .5,
        'teacher_minus_selected_score': teacher['pdm_score'] - selected['pdm_score'],
        'oracle_minus_selected_score': (candidates[oracle]['pdm_score'] - selected['pdm_score']
                                        if oracle is not None else None)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--labels-summary', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assert not args.output.exists()
    records, sources, seen = [], [], set()
    for path in sorted(args.labels_summary):
        bundle = load_bundle(path)
        sources.append(bundle['refs'])
        for key, row in sorted(bundle['rows'].items()):
            assert key not in seen
            seen.add(key)
            record = bundle['labels'][key]
            refs = validate_payload(record, bundle['cached'][key], path, bundle['manifest_sha'])
            item = json.loads(Path(refs['producer_item']['path']).read_text())
            records.append({'key': key, 'scene_id': row['scene_id'],
                'parent_session': row['parent_session'], 'source_kind': row['source_kind'],
                'lateral_offset_m': row['lateral_offset_m'], 'research_split': 'train',
                'input_manifest': bundle['refs']['manifest'], 'native_label_item': refs['producer_item'],
                **diagnose(item['raw_replay_metrics'])})
    by_parent = collections.defaultdict(list)
    for record in records:
        by_parent[record['scene_id']].append(record)
    controls = []
    for sid, rows in sorted(by_parent.items()):
        real = next(r for r in rows if r['source_kind'] == 'source_real')
        zero = next(r for r in rows if r['source_kind'] == 'zero_render')
        controls.append({'scene_id': sid, 'real_passes': real['selected_passes'],
            'zero_passes': zero['selected_passes'],
            'zero_minus_real_score': zero['selected_metrics']['pdm_score'] - real['selected_metrics']['pdm_score'],
            'scope': 'Render/calibration plus native stage-weight differences; not pure appearance'})
    report = {'schema': 'policy_recovery_diagnostic_v1', 'status': 'complete_diagnostic',
        'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'policy_checkpoint_sha256': RELEASE_SHA256, 'sources': sources,
        'test_data_used': False, 'gpu_hours': 0, 'optimizer_updates': 0,
        'user_authorized_model_conditioned_design': True,
        'source_states_were_selected_before_this_model_diagnostic': True,
        'category_counts': dict(collections.Counter(r['category'] for r in records)),
        'shifted_category_counts': dict(collections.Counter(r['category'] for r in records if r['source_kind'] == 'shifted_render')),
        'controls': controls, 'records': records,
        'scope': 'Initial current-policy ability map on 13 qualified TRAIN states, including real controls. Existing native replay metrics only, not official EPDMS, new synthesis, or an executed adaptive loop.',
        'limitations': ['Small scene/session support; no generalization claim.',
            'Candidate oracle is diagnostic only, never an inference-time oracle.',
            'No feasible individual candidate does not mathematically rule out a feasible blend.',
            'Teacher is a qualified finite-grid planner, not a proven global optimum.',
            'Future expert/raw metrics are supervision and acquisition signals only; policy inputs remain causal.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ['status', 'category_counts', 'shifted_category_counts', 'controls']}))


if __name__ == '__main__':
    main()
