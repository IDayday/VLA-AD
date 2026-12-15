"""Aggregate closed-loop and exact full-geometry nuPlan experiments."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


def metrics(cases, mode):
    cost = Counter()
    outcomes = Counter()
    stage_times = defaultdict(list)
    mismatches = []
    for case in cases:
        if 'error' in case:
            continue
        chains = defaultdict(list)
        for row in case['rows']:
            if row['mode'] == mode:
                chains[row['action']].append(row)
        if not chains:
            continue
        cost['tested_cases'] += 1
        for stage, amount in case['shared_s'].items():
            cost[stage] += amount
        for action, rows in chains.items():
            first_ambiguous = next((row for row in rows if row['geometry_bit'] is None), None)
            cost['n_query_assuming_background_invariance'] += first_ambiguous is not None
            for row in rows:
                cost['total_labels'] += 1
                outcomes['pass'] += row['bit']
                outcomes['rear_or_other_idm_contact'] += bool(row['residual_dynamic'])
                outcomes['front_contact'] += bool(row['native_hits']['front'])
                outcomes['static_contact'] += bool(row['native_hits']['static'])
                outcomes['other_dynamic_contact'] += bool(row['native_hits']['other_dynamic'])
                outcomes['off_drivable'] += not row['route']['drivable']
                outcomes['insufficient_route_progress'] += not row['route']['progress']
                if row['geometry_bit'] is None:
                    cost['n_query_conservative_geometry_first'] += 1
                    cost['conservative_geometry_first_idm_and_scoring_s'] += (
                        row['cached_ego_idm_or_replay_s'] + row['full_trace_geometry_s'])
                    if row['bit'] != first_ambiguous['bit']:
                        cost['assuming_invariance_wrong_labels'] += 1
                        mismatches.append(dict(token=case['scenario']['token'], action=action, world=row['world'],
                                               source=first_ambiguous['world'], predicted=first_ambiguous['bit'], bit=row['bit'],
                                               residual_dynamic=row['residual_dynamic']))
                    guard = row.get('causal_guard', {})
                    if guard.get('seconds') is not None:
                        stage_times['causal_guard_s'].append(guard['seconds'])
                    if guard.get('certified'):
                        cost['native_dependency_guard_certified'] += 1
                    else:
                        cost['n_query_with_native_dependency_guard'] += 1
                        cost['native_dependency_guard_idm_and_scoring_s'] += (
                            row['cached_ego_idm_or_replay_s'] + row['full_trace_geometry_s'])
                elif row['geometry_bit'] != row['bit']:
                    raise ValueError('A claimed exact geometry decision disagrees with native simulation')
                else:
                    cost['geometry_decided'] += 1
                if row['tracking_matches_cached'] is not None:
                    cost['native_parity_checks'] += 1
                    if not row['tracking_matches_cached']:
                        raise ValueError('Native trajectory parity failed')
                for stage in ('known_geometry_s', 'cached_ego_idm_or_replay_s', 'full_trace_geometry_s',
                              'native_s', 'native_score_s'):
                    if row[stage] is not None:
                        stage_times[stage].append(row[stage])
    timings = {name: {'count': len(times), 'sum': sum(times), 'median': median(times), 'min': min(times), 'max': max(times)}
               for name, times in stage_times.items()}
    return {'counts': dict(cost), 'outcomes': dict(outcomes), 'per_cell_seconds': timings,
            'background_invariance_mismatches': mismatches}


def changed_effects(cases):
    counts = Counter()
    flip_examples = []
    for case in cases:
        if 'error' in case:
            continue
        for effect in case['effects']:
            if effect['world'] == effect['baseline']:
                continue
            counts['world_pairs'] += 1
            counts['trajectory_changed'] += bool(effect['changed_idm_tokens'] or effect['presence_changed'])
            counts['static_changed'] += effect['static_changed']
            counts['other_dynamic_contact_set_changed'] += effect['any_other_dynamic_changed']
            counts['residual_contact_bit_changed'] += effect['background_bit_changed']
            counts['residual_contact_bit_changed_and_front_clear'] += (
                effect['background_bit_changed'] and effect['front_clear_in_both'])
            counts['front_contact_changed'] += effect['front_contact_changed']
            counts['overall_bit_changed'] += effect['overall_bit_changed']
            if effect['background_bit_changed']:
                flip_examples.append({'token': case['scenario']['token'], **effect})
        for row in case.get('replanning_diagnostic') or []:
            if 'error' in row:
                counts['replanning_errors'] += 1
                continue
            if row['world'] != row['baseline_world']:
                counts['replanning_world_pairs'] += 1
                counts['replanning_ego_changed_gt_1cm'] += row['ego_delta_m'] > .01
    return {'counts': dict(counts), 'residual_contact_flip_examples': flip_examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = [json.loads(path.read_text()) for root in args.results for path in sorted(root.glob('????????????????.json'))]
    tokens = [case['scenario']['token'] for case in cases]
    if not cases or len(tokens) != len(set(tokens)):
        parser.error('Expected one or more unique per-token receipts')
    result = {
        'sources': [str(path) for path in args.results],
        'cases': len(cases), 'recordings': len({case['scenario']['recording'] for case in cases}),
        'cities': dict(Counter(case['scenario']['city'] for case in cases)),
        'case_errors': {case['scenario']['token']: case['error'] for case in cases if 'error' in case},
        'proposal_errors': {case['scenario']['token']: case['proposal_errors'] for case in cases if case.get('proposal_errors')},
        'log_replay': metrics(cases, 'log_replay'), 'reactive': metrics(cases, 'reactive'),
        'intervention_effects': changed_effects(cases),
    }
    with args.output.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    print(f"Read {result['cases']} receipts with {len(result['case_errors'])} case errors.")


if __name__ == '__main__':
    main()
