"""Validate manual image-based audit decisions and summarize Super auto-label quality."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from math import fsum
from statistics import median

from full_navtest import PRED, check_prediction, read, utc
from navtest_autolabel import PERFORMANCE, ROOT
from prepare import write_json

THRESHOLD = 85
GATES = ('clear', 'uncertain', 'critical_motion', 'critical_scene', 'critical_both')
FIELDS = ('critical_components_analysis', 'ego_vehicle_motion_analysis', 'trajectory_analysis', 'chain_of_causation')


def avg(rows, name):
    return fsum(r[name] for r in rows) / len(rows)


def summarize(rows):
    if not rows:
        return {'count': 0}
    return {'count': len(rows), 'mean': avg(rows, 'score'), 'median': median(r['score'] for r in rows),
            'at_least_85': sum(r['score'] >= THRESHOLD for r in rows), 'eligible': sum(r['eligible'] for r in rows),
            'gates': dict(Counter(r['gate'] for r in rows)),
            'dimension_means': {k: avg(rows, k) for k in ('motion', 'grounding', 'causality', 'structure')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    execution = read(ROOT / 'generation.json')
    reviewed = read(ROOT / ('review-evidence-full.json' if args.full else 'review-evidence.json'))
    cohort = read(ROOT / 'review-cohort.json')
    manifest = {r['token']: r for r in read(ROOT / 'manifest.json')}
    paths = sorted((ROOT / 'labels').glob('*.json'))
    errors = [read(p) for p in paths if p.stem.endswith('-error')]
    labels = {p.stem: read(p) for p in paths if not p.stem.endswith('-error')}
    ends = datetime.fromisoformat(execution['ended']).timestamp()
    if (execution['status'] != 'COMPLETE_TIMEBOX' or ends > execution['deadline_epoch'] + 2 or
        (len(labels) + len(errors), len(labels), len(errors)) !=
        (execution['attempted'], execution['labeled'], execution['errors'])):
        raise ValueError('Label archive and time budget do not match the run receipt')
    tokens = set(labels) | {r['token'] for r in errors}
    prefix = [r['token'] for r in manifest.values() if r['status'] == 'ready'][:execution['attempted']]
    if len(prefix) != len(tokens) or set(prefix) != tokens:
        raise ValueError('This timed run must attempt a unique ordered prefix of ready scenes')
    for token, record in labels.items():
        c = record['conditioning']
        if (record['token'], record['future_conditioning'], c['camera_frame_count'], c['future_camera_frames_consumed'],
            c['history_trajectory_steps'], c['future_trajectory_steps']) != (token, 'recorded', 4, False, 16, 64):
            raise ValueError(f'Unexpected conditioning for {token}')
        if record['trajectory_source'] not in ('navsim_pose', 'nuplan_pose') or list(record['coc']) != list(FIELDS):
            raise ValueError(f'Invalid source or four-field schema for {token}')
        if not record['coc']['chain_of_causation']:
            raise ValueError(f'Missing CoC for {token}')

    with (ROOT / 'review-decisions.tsv').open() as stream:
        decisions = list(csv.DictReader(stream, dialect='excel-tab'))
    ids = [int(d['id']) for d in decisions]
    if len(ids) != len(reviewed) or len(ids) != len(set(ids)) or set(ids) != {r['audit_id'] for r in reviewed}:
        raise ValueError('Every selected camera and trajectory bundle needs exactly one manual decision')
    if args.full and (len(reviewed) != len(labels) or {r['token'] for r in reviewed} != set(labels)):
        raise ValueError('Every official label needs its own visual audit')
    evidence = {r['audit_id']: r for r in reviewed}
    records = []
    for decision in sorted(decisions, key=lambda r: int(r['id'])):
        source = evidence[int(decision['id'])]
        token = source['token']
        label = labels[token]
        if len(source['camera_sources']) < 9 or not (ROOT / source['image']).is_file():
            raise ValueError(f'Incomplete camera evidence for {token}')
        values = {k: float(decision[k]) for k in ('motion', 'grounding', 'causality')}
        if not all(0 <= values[k] <= bound for k, bound in (('motion', 40), ('grounding', 35), ('causality', 20))):
            raise ValueError(f'Invalid manual score for {token}')
        if decision['gate'] not in GATES or not decision['evidence'].strip():
            raise ValueError(f'Missing visual evidence or disposition for {token}')
        structure = 1 + sum(bool(v) for v in label['coc'].values())
        score = fsum(values.values()) + structure
        records.append({k: source[k] for k in ('audit_id', 'token', 'performance', 'audit_purpose', 'image', 'log_name',
                                               'session', 'PDMS', 'ePDMS', 'metric_flags')}
                       | values | {'structure': structure, 'score': score, 'gate': decision['gate'],
                         'eligible': score >= THRESHOLD and decision['gate'] == 'clear',
                         'review_evidence': decision['evidence'], 'coc': label['coc']['chain_of_causation']})

    stratified = [r for r in records if r['audit_purpose'] == 'stratified']
    stress = [r for r in records if r['audit_purpose'] not in ('stratified', 'generation_remainder')]
    original = [r for r in records if r['audit_purpose'] != 'generation_remainder']
    if [r['token'] for r in cohort['rows']] != [r['token'] for r in original]:
        raise ValueError('Manual review does not match the frozen audit sample')
    coverage = Counter(f"{r['performance']}/{r['motion']}" for r in labels.values())
    result = {'status': 'PASS', 'time': utc(), 'threshold': THRESHOLD, 'generation': execution,
              'generation_model': 'released Alpamayo 2 Super', 'generation_fields': {k: sum(bool(r['coc'][k]) for r in labels.values()) for k in FIELDS},
              'all_fields_nonempty': sum(all(r['coc'].values()) for r in labels.values()),
              'recorded_trajectory_sources': dict(Counter(r['trajectory_source'] for r in labels.values())),
              'generated_groups': {p: sum(r['performance'] == p for r in labels.values()) for p in PERFORMANCE},
              'generated_strata': dict(coverage), 'median_seconds_per_label': median(r['seconds'] for r in labels.values()),
              'stratified_review': summarize(stratified), 'stress_review': summarize(stress), 'all_review': summarize(records),
              'audit_pool_size': cohort['available_labels'], 'audit_frozen_at': cohort['frozen'], 'audit_started_early': cohort['early'],
              'threshold_sensitivity': {str(t): sum(r['score'] >= t and r['gate'] == 'clear' for r in stratified)
                                        for t in (80, THRESHOLD, 90)},
              'review_sessions': len({r['session'] for r in records}), 'review_logs': len({r['log_name'] for r in records}),
              'stratified_by_planning_group': {p: summarize([r for r in stratified if r['performance'] == p]) for p in PERFORMANCE},
              'all_by_planning_group': {p: summarize([r for r in records if r['performance'] == p]) for p in PERFORMANCE},
              'stress_tags': dict(Counter(r['audit_purpose'] for r in stress)), 'rows': records}
    if args.full:
        archive = ROOT / 'planning-autolabel-review.jsonl'
        temporary = archive.with_suffix('.tmp')
        with temporary.open('w') as stream:
            for record in records:
                token = record['token']
                prediction = read(PRED / f'{token}.json')
                check_prediction(prediction, token)
                source = evidence[record['audit_id']]
                auto = labels[token]
                entry = {
                    'token': token, 'original_super_planning': prediction | {
                        'future_seconds': [i * .5 for i in range(1, 9)], 'coordinates': 'ego_local_x_forward_y_left_yaw_rad',
                        'source': str(PRED / f'{token}.json'), 'PDMS': record['PDMS'], 'ePDMS': record['ePDMS']},
                    'official_auto_labeling': {key: auto[key] for key in ('seed', 'coc', 'raw_text', 'conditioning',
                                                'generation_attempts', 'camera_paths_by_frame', 'future_conditioning')},
                    'recorded_future': {'source': auto['trajectory_source'], 'xy_m': source['recorded_future_xy_m'],
                                        'offsets_us': source['recorded_future_timestamps_us']},
                    'review': record | {'motion_stats': source['motion_stats'], 'camera_sources': source['camera_sources']},
                }
                stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + '\n')
        temporary.replace(archive)
        result['complete_review_archive'] = {'path': archive.name, 'rows': len(records),
                                             'sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}
    write_json(ROOT / 'review-accepted.json', result)
    print(result['stratified_review'], result['stress_review'], flush=True)


if __name__ == '__main__':
    main()
