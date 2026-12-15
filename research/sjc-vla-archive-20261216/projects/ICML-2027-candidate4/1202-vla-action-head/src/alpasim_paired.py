"""Recover paired scores from the official AlpaSim Evaluator on the frozen 875 clips."""
import argparse
import csv
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from alpasim_contract import TASK, SEED, SCENES, digest, population, task_path, write


ARMS = ('direct', 'native')
BOOT = 270986
DRAWS = 5000


def metrics(path):
    d = json.loads(path.read_bytes())
    if not d['scene_score_enabled'] or len(d['metrics_results']) != 1:
        raise ValueError('Expected one evaluated arm with official scene scores enabled')
    rows = {}
    for r in d['rollouts']:
        clip, sep, window = r['scene_key'].partition('@t0=')
        if not sep or window != 'AUTO' or clip in rows or not 0 <= r['score'] <= 1:
            raise ValueError('Duplicated or invalid scene-score record')
        rows[clip] = r
    return rows, d['score_criteria']


def bootstrap(matrix, seed):
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(DRAWS//100):
        indices = rng.integers(0, len(matrix), size=(100, len(matrix)))
        means.extend(matrix[indices].mean(axis=1))
    return np.quantile(means, [.025, .975], axis=0).T.tolist()


def main(output):
    output = Path(output).resolve()
    if output != TASK/'results/alpasim-frozen-paired':
        output = task_path(output)
    root = TASK/'records/alpasim-final875-acceptance'
    proof = root/'acceptance.json'
    d = json.loads(proof.read_bytes())
    suite = population()
    if (d['status'] != 'accepted' or d['scenes_per_arm'] != SCENES or set(d['data']) != set(suite)
            or d['binding'][1] != SEED or d['binding'][2] != digest(TASK/'weights/frozen-primary-v1/primary-s2.pt')):
        raise ValueError('Expected complete AlpaSim acceptance on the frozen seed, clips and primary head')
    sources = {}
    entries = {}
    criteria = {}
    clips = sorted(suite)
    for arm in ARMS:
        file = root/arm/'results-summary.json'
        entries[arm], criteria[arm] = metrics(file)
        if set(entries[arm]) != set(suite):
            raise ValueError('Evaluator clip roster differs from the accepted sensor traces')
        sources[arm] = digest(file)
    if criteria['native'] != criteria['direct']:
        raise ValueError('Score criteria differ across arms')
    matrix = []
    rows = []
    for clip in clips:
        row = {'clip': clip}
        pair = d['data'][clip]
        for arm in ARMS:
            official = entries[arm][clip]
            source = pair['rows'][arm]
            if (official['rollout_id'] != f"{SEED}__{source['rollout_uuid']}"
                    or source['clip_id'] != clip or source['model'] != arm):
                raise ValueError(f'Rollout identity mismatch for {clip} {arm}')
            row[arm] = official['score']
            row[arm+'_at_fault_incident'] = int(official['metrics']['offroad_or_collision_at_fault'])
            row[arm+'_distance_m'] = official['metrics']['dist_traveled_m']
            row[arm+'_decisions'] = pair['decisions'][arm]
        row['direct_minus_native'] = row['direct'] - row['native']
        rows.append(row)
        matrix.append([row['direct'], row['native'], row['direct_minus_native']])
    matrix = np.asarray(matrix)
    means = matrix.mean(axis=0)
    for i, arm in enumerate(ARMS):
        ref = d['metrics'][arm]
        if (abs(means[i] - ref['Scene Score (0-1)']) > 1e-10
                or sum(r[arm+'_at_fault_incident'] for r in rows) != ref['rollouts_with_at_fault_incident']
                or abs(sum(r[arm+'_distance_m'] for r in rows)/1000 - ref['observed_distance_km_all_repetitions']) > 1e-8):
            raise ValueError('Independent clip summary disagrees with the official results')
    cis = bootstrap(matrix, BOOT)
    target = output
    if target.exists():
        previous = json.loads((target/'complete.json').read_bytes())
        if (previous['acceptance_sha256'] == digest(proof) and previous['source_sha256'] == digest(Path(__file__))
                and previous['per_clip_sha256'] == digest(target/'paired-scenes.csv')):
            return
        raise ValueError('Existing paired analysis has different provenance')
    output = target.with_name('.'+target.name+'-'+uuid4().hex)
    output.mkdir(parents=True)
    per_scene = output/'paired-scenes.csv'
    with per_scene.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    result = {'status': 'verified_875_paired_official_scores', 'clips': len(clips), 'rollouts': 2*len(clips),
              'seed': SEED, 'arms': ARMS, 'acceptance_sha256': digest(proof), 'official_sha256': sources,
              'score_criteria': criteria['direct'], 'direct': float(means[0]), 'native': float(means[1]),
              'direct_minus_native': float(means[2]), 'direct_minus_native_ci95': cis[2],
              'ci95': dict(zip((*ARMS, 'direct_minus_native'), cis)), 'bootstrap_unit': 'paired clip',
              'bootstrap_draws': DRAWS, 'bootstrap_seed': BOOT, 'above_below_tied':
              [int((matrix[:,2] > 0).sum()), int((matrix[:,2] < 0).sum()), int((matrix[:,2] == 0).sum())],
              'non_alpamayo_threshold': .6, 'threshold_met': bool(means[0] >= .6),
              'incident_distance': {a: d['metrics'][a]['At-fault Incident Distance (km)'] for a in ARMS},
              'per_clip_sha256': digest(per_scene), 'source_sha256': digest(Path(__file__))}
    write(output/'complete.json', result)
    output.rename(target)
    print(result['status'], result['clips'], result['direct'], result['native'], result['direct_minus_native_ci95'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=TASK/'results/alpasim-frozen-paired')
    args = parser.parse_args()
    main(args.output)
