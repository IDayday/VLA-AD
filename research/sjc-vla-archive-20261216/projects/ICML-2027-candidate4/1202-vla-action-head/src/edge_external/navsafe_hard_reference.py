"""Compare the source-frozen hard readout to both original 64-menu policies and the native expert."""

import argparse
from collections import Counter
import csv

import numpy as np

from navsafe_expert_comparison import ARMS, BODY, EXPERT_NAMES, LOCAL, LOCAL_NAMES, ROOT, verify
from navsafe_runner import read, sha, write
from submit_campaign import BASELINE


HARD = ARMS[1]
CONTROLS = (*BASELINE, 'expert')
OLD_NAMES = ('paired-gate-v1', *(f'paired-interleave-{i:02}-v3' for i in range(4)))
FINAL = ROOT / 'source-hard-original64-expert-v1'


def compare(gate_only):
    lock = read(ROOT / 'freeze.json')
    source_ids = {row['token']: row['source_recording'] for row in lock['rows']}
    declared = set(lock['gate_tokens'] if gate_only else source_ids)
    sets = [(ROOT, OLD_NAMES, BASELINE), (LOCAL, LOCAL_NAMES, ARMS), (ROOT, EXPERT_NAMES, ('expert',))]
    merged = {}
    for root, names, arms in sets:
        names = names[:1] if gate_only else names
        values = verify(root, names, arms)
        if set(values) != declared:
            raise ValueError('The raw native and source-frozen readouts must cover exactly the same declared scenes')
        for token, rows in values.items():
            merged.setdefault(token, {}).update(rows)
    for token, arms in merged.items():
        first = arms[HARD]['observed']['first']
        if any(event['observed']['first'] != first for event in arms.values()):
            raise ValueError(f'Physical first observations differ for the four-way NavSafe witnesses: {token}')
    scopes = {}
    for compare_arm in CONTROLS:
        accepted = [t for t in sorted(declared) if all(merged[t][a]['state'] == 'SCORED' for a in (HARD, compare_arm))]
        delta = np.array([merged[t][HARD]['score'] - merged[t][compare_arm]['score'] for t in accepted])
        if not len(delta):
            raise ValueError('Both compared NavSafe arms must have at least one matched scored scene')
        row = {'scorable': len(accepted), 'delta': float(delta.mean()),
               'paired_means': {arm: float(np.mean([merged[t][arm]['score'] for t in accepted])) for arm in (HARD, compare_arm)},
               'at_least_three_points': delta.mean() >= 3, 'score_outcomes': dict(Counter('improved' if v > 0 else 'regressed' if v < 0 else 'tied' for v in delta))}
        if not gate_only:
            blocks, index = np.unique([source_ids[t] for t in accepted], return_inverse=True)
            boot = np.random.default_rng(271011).multinomial(len(blocks), np.full(len(blocks), 1/len(blocks)), size=10000)
            runs = boot @ np.bincount(index, weights=delta) / (boot @ np.bincount(index))
            row.update({'recording_cluster_ci95': np.quantile(runs, [.025,.975]).tolist(), 'recordings': len(blocks)})
        row['at_least_three_points'] = bool(row['at_least_three_points'])
        scopes[compare_arm] = row
    folder = FINAL / ('prespecified-gate' if gate_only else 'full')
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'scene-scores.csv'
    with path.open('w') as stream:
        csv_writer = csv.writer(stream)
        csv_writer.writerow(['scenario', 'source_recording', HARD, *CONTROLS])
        csv_writer.writerows([token, source_ids[token], *(merged[token][arm]['score'] for arm in (HARD,*CONTROLS))] for token in sorted(merged))
    write(folder/'complete.json', {'status': 'NAVSAFE_HARD_NATIVE_SAME_SCENE_CONTROLS', 'hard_identity': HARD,
          'scope': 'Prespecified hardware acceptance cohort' if gate_only else 'Full frozen 280-scene NavSafe cohort',
          'scenes': len(merged), 'delta_same_scene': scopes, 'input_freeze_sha256': sha(ROOT/'freeze.json'),
          'scene_scores_sha256': sha(path), 'outer_source_policy_origin': 'hard-behavior, epsilon .0025, frozen as a source comparator'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate', action='store_true')
    compare(parser.parse_args().gate)
