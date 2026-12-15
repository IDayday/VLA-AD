"""Pair the independently verified native G2 expert with the frozen local NavSafe heads."""

import argparse
import csv
from collections import Counter

import numpy as np

from navsafe_runner import ROOT, actions, read, sha, write
from local_c4_entry import ARMS


LOCAL = ROOT / 'local-consensus'
EXPERT_NAMES = ('expert-matched-gate-v1', *(f'expert-matched-balanced-{i:02}-v1' for i in range(4)))
LOCAL_NAMES = ('paired-gate-v1', *(f'balanced-shard-{i:02}-v1' for i in range(4)))
TARGET = ROOT / 'local-consensus-native-expert-v1'
BODY = ROOT / 'expert-matched-baseline-v1'
ALL_ARMS = (*ARMS, 'expert')


def verify(root, batches, arms):
    frozen = sha(root / 'freeze.json')
    observed = {}
    for name in batches:
        batch = root / name
        proof = read(batch / 'accepted.json')
        if (proof['status'] != 'VERIFIED_REAL_NAVSAFE_ROLLOUTS' or proof['freeze_sha256'] != frozen
                or tuple(proof['arms']) != tuple(arms) or proof['mode'] not in ('gate', 'full')):
            raise ValueError(f'Unverified formal native NavSafe batch: {batch}')
        for token in proof['scenes']:
            if token in observed:
                raise ValueError(f'Duplicate native outcomes for {token}')
            outcome = {}
            for arm in arms:
                proof_path = batch / 'episodes' / token / arm / 'accepted.json'
                event = read(proof_path)
                run = proof_path.parent / event['run'].rsplit('/', 1)[-1]
                scored = event['state'] == 'SCORED'
                native = run / ('navsafe_metrics.json' if scored else 'event_outcome.json')
                if ((event['token'], event['arm'], event['freeze_sha256']) != (token, arm, frozen)
                        or event['state'] not in ('SCORED', 'UNSCORABLE_EVENT_NOT_MET') or sha(native) != event['metric_sha256']
                        or event['observed'] != actions(run, False)):
                    raise ValueError(f'Mismatched native input or episode result for {token}/{arm}')
                if scored and read(native)['metrics']['driving_score'] != event['score']:
                    raise ValueError(f'The verified score does not match the native evaluator for {token}/{arm}')
                outcome[arm] = event
            observed[token] = outcome
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    raw, local = [read(root / 'freeze.json') for root in (ROOT, LOCAL)]
    if {k: v for k, v in raw.items() if k != 'frozen_weights'} != {k: v for k, v in local.items() if k != 'frozen_weights'}:
        raise ValueError('Native expert and source-local policies must have the exact same scene, camera and controller freeze')
    a, b = verify(LOCAL, LOCAL_NAMES, ARMS), verify(ROOT, EXPERT_NAMES, ('expert',))
    clusters = {entry['token']: entry['source_recording'] for entry in raw['rows']}
    if set(a) != set(b) or set(a) != set(clusters) or len(clusters) != 280:
        raise ValueError('Every primary local policy and the true expert must cover the identical 280 scenes')
    rows = {case: {**a[case], **b[case]} for case in sorted(clusters)}
    for case, groups in rows.items():
        first = groups[ALL_ARMS[0]]['observed']['first']
        if any(event['observed']['first'] != first for event in groups.values()):
            raise ValueError(f'Nonpaired physical initial observations for {case}')
    scores, differences = {}, {}
    for arm in ALL_ARMS:
        values = [item[arm] for item in rows.values()]
        native = [row['score'] for row in values if row['state'] == 'SCORED']
        scores[arm] = {'mean': float(np.mean(native)), 'scored': len(native), 'unscorable': len(values) - len(native),
                       'successes': sum(x['success'] for x in values), 'termination': dict(Counter(x['reason'] for x in values))}
    main = ALL_ARMS[0]
    for comparator in ALL_ARMS[1:]:
        matched = [case for case, groups in rows.items() if all(groups[arm]['state'] == 'SCORED' for arm in (main, comparator))]
        delta = np.array([rows[case][main]['score'] - rows[case][comparator]['score'] for case in matched])
        recordings, index = np.unique([clusters[case] for case in matched], return_inverse=True)
        weights = np.random.default_rng(271011).multinomial(len(recordings), np.full(len(recordings), 1 / len(recordings)), size=10000)
        interval = np.quantile(weights @ np.bincount(index, weights=delta) / (weights @ np.bincount(index)), [.025, .975]).tolist()
        differences[comparator] = {'mean': float(delta.mean()), 'ci95_source_recordings': interval, 'paired_scorable': len(matched),
                                   'source_recordings': len(recordings), 'at_least_three_points': float(delta.mean()) >= 3}
    TARGET.mkdir(exist_ok=False)
    csv_path = TARGET / 'paired-scores.csv'
    with csv_path.open('w') as stream:
        csv_writer = csv.writer(stream)
        csv_writer.writerow(['scene', 'source_recording', *ALL_ARMS])
        csv_writer.writerows([case, clusters[case], *(groups[arm]['score'] for arm in ALL_ARMS)] for case, groups in rows.items())
    write(TARGET / 'complete.json', {'status': 'NAVSAFE_NATIVE_EXPERT_AND_SAME_MENU_PAIRED_COMPLETE', 'cases': len(rows),
                                    'scores': scores, 'main_minus': differences, 'paired_scores_sha256': sha(csv_path),
                                    'main_above_50': scores[main]['mean'] > 50,
                                    'source_aggregates': {str(path): sha(path) for path in (BODY / 'complete.json', LOCAL / 'paired-aggregate-v1/complete.json')},
                                    'freeze_sha256': {'native': sha(ROOT / 'freeze.json'), 'local': sha(LOCAL / 'freeze.json')}})


if __name__ == '__main__':
    main()
