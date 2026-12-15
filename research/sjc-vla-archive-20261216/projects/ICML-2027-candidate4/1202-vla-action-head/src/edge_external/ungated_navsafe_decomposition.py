"""Decompose the verified 280-scene ungated result with two paired native controls."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from navsafe_expert_comparison import EXPERT_NAMES, ROOT, verify
from navsafe_hard_reference import OLD_NAMES
from navsafe_runner import read, sha, write
from submit_campaign import BASELINE
from ungated_entry import ARM, NAV
from ungated_results import NAV_CASES

DEST = NAV / 'matched-full'
CONTROLS = ('winner', 'expert')
OUTCOMES = ('off_drivable', 'contact_at_fault', 'success')
METRICS = ('ds', 'progress', 'penalty', 'rounding', *OUTCOMES)


def row_outcomes(event):
    file = Path(event['run']) / 'navsafe_metrics.json'
    if event['state'] != 'SCORED' or sha(file) != event['metric_sha256']:
        raise ValueError('Require scored and authenticated native episodes for the decomposition')
    metrics = read(file)
    score = metrics['metrics']['driving_score']
    termination = metrics['termination']['reason']
    success = bool(metrics['metrics']['success'])
    if (score, termination, success) != (event['score'], event['reason'], event['success']):
        raise ValueError('Official episode receipt and native score fields disagree')
    breakdown = metrics['driving_score_breakdown']
    return {'ds': score, 'route_completion_pct': breakdown['route_completion_pct'],
            'penalty_multiplier': breakdown['penalty'], 'reason': termination,
            'off_drivable': int(termination == 'off_drivable'), 'contact_at_fault': int(termination == 'contact_at_fault'),
            'success': int(success), 'native_sha256': event['metric_sha256']}


def differences(main, baseline):
    d = main['ds'] - baseline['ds']
    ra, rb = (arm['route_completion_pct'] for arm in (main, baseline))
    fa, fb = (arm['penalty_multiplier'] for arm in (main, baseline))
    progression = (ra-rb) * (fa+fb)/2
    penalty = (fa-fb) * (ra+rb)/2
    return {'ds': d, 'progress': progression, 'penalty': penalty, 'rounding': d-progression-penalty,
            **{name: 100 * (main[name] - baseline[name]) for name in OUTCOMES}}


def block_bounds(keys, data):
    blocks, indexes = np.unique(keys, return_inverse=True)
    if len(blocks) < 2:
        raise ValueError('Need at least two resampling blocks')
    counts = np.bincount(indexes)
    sums = np.stack([np.bincount(indexes, weights=col) for col in data.T], axis=1)
    weights = np.random.default_rng(271011).multinomial(len(blocks), np.ones(len(blocks))/len(blocks), size=10000)
    replicate = (weights @ sums) / (weights @ counts)[:, None]
    return {'n_blocks': len(blocks), 'interval95': dict(zip(METRICS, np.quantile(replicate, [.025, .975], axis=0).T.tolist(), strict=True))}


def summary(rows):
    data = np.array([[row['differences'][k] for k in METRICS] for row in rows])
    return {'n': len(rows), 'native_means': {arm: {metric: float(np.mean([row[arm][metric] for row in rows]))
                for metric in ('ds', 'route_completion_pct', 'penalty_multiplier')} for arm in ('ungated', 'baseline')},
            'paired_mean_delta': dict(zip(METRICS, data.mean(axis=0).tolist(), strict=True)),
            'by_recording': block_bounds([row['source_recording'] for row in rows], data),
            'by_reconstruction': block_bounds([row['reconstruction'] for row in rows], data),
            'binary': {name: {'ungated_count': sum(row['ungated'][name] for row in rows),
                'baseline_count': sum(row['baseline'][name] for row in rows),
                'ungated_only': sum(row['ungated'][name] == 1 and row['baseline'][name] == 0 for row in rows),
                'baseline_only': sum(row['ungated'][name] == 0 and row['baseline'][name] == 1 for row in rows),
                'both': sum(row['ungated'][name] == row['baseline'][name] == 1 for row in rows)} for name in OUTCOMES},
            'termination_pair_counts': [{'ungated': a, 'baseline': b, 'count': n} for (a,b),n in
                Counter((row['ungated']['reason'], row['baseline']['reason']) for row in rows).most_common()]}


def main():
    official = read(DEST / 'complete.json')
    if official['scenes'] != 280 or official['main']['scored'] != 280 or sha(DEST / 'paired-scenes.csv') != official['scene_score_sha256']:
        raise ValueError('Need the certified ungated 280 native pairing')
    inspected = {row['token']: row for row in read(ROOT / 'freeze.json')['rows']}
    ungated = verify(NAV, NAV_CASES, (ARM,))
    sources = {'winner': verify(ROOT, OLD_NAMES, BASELINE), 'expert': verify(ROOT, EXPERT_NAMES, ('expert',))}
    results, measurements = {}, []
    for axis in CONTROLS:
        reference = sources[axis]
        if set(inspected) != set(ungated) or ungated.keys() != reference.keys():
            raise ValueError('Source roster does not match the paired decomposition')
        rows = []
        for token, item in inspected.items():
            first, second = ungated[token][ARM], reference[token][axis]
            if first['observed']['first'] != second['observed']['first']:
                raise ValueError(f'Mismatched pre-control camera and pose at {token}')
            a, b = row_outcomes(first), row_outcomes(second)
            rows.append({'scene': token, 'source_recording': item['source_recording'], 'reconstruction': item['log'],
                         'edited': item['edited'], 'reference': axis, 'ungated': a, 'baseline': b, 'differences': differences(a,b)})
        complete = summary(rows)
        if abs(complete['paired_mean_delta']['ds'] - official['comparisons'][axis]['delta']) > 1e-9:
            raise ValueError('Native decomposition disagrees with the certified DS pair')
        results[axis] = {'full': complete, 'edited': summary([row for row in rows if row['edited']]),
                         'unedited': summary([row for row in rows if not row['edited']])}
        measurements.extend(rows)
    output = DEST / 'native-score-decomposition-scenes.csv'
    with output.open('w', newline='') as stream:
        fields = ('scene', 'source_recording', 'reconstruction', 'edited', 'reference')
        formatter = lambda row: {**{f: row[f] for f in fields},
            **{f'{arm}_{name}': val for arm in ('ungated', 'baseline', 'differences') for name, val in row[arm].items()}}
        writer = csv.DictWriter(stream, fieldnames=tuple(formatter(measurements[0])))
        writer.writeheader()
        writer.writerows(formatter(row) for row in measurements)
    write(DEST / 'native-score-decomposition.json', {'formal_native_result_sha256': sha(DEST / 'complete.json'), 'scope': 280,
         'arms': (ARM, *CONTROLS), 'binary_difference_unit': 'percentage points', 'resampling_draws': 10000,
         'reconstruction_key': 'native source log segment shared across original and edited scenarios',
         'recording_key': 'native source recording ID spanning associated reconstruction segments',
         'formula': 'ΔDS = Δprogress × mean(factors) + Δfactor × mean(progress) + native rounding residual.',
         'scope_of_inference': 'Algebraic description of each finished paired episode. The two single-replan shared-prefix interventions are separate.',
         'cases_csv_sha256': sha(output), 'comparisons': results})


if __name__ == '__main__':
    main()
