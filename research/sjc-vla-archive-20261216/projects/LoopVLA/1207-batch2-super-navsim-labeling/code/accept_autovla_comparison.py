"""Validate the paired visuals and review, with aggregate scores by sampling group."""
from collections import Counter
from csv import DictReader
import json
from statistics import mean
from hashlib import sha256

from select_autovla_comparison import ROOT, read, write

RANGES = {'motion': 40, 'facts': 35, 'causation': 25}


def review():
    raw_pairs = ROOT / 'paired-labels.jsonl'
    with raw_pairs.open() as stream:
        pairs = {p['token']: p for p in map(json.loads, stream)}
    evidence = {r['audit_id']: r for r in read(ROOT / 'evidence.json')}
    with (ROOT / 'review.tsv').open() as stream:
        decisions = list(DictReader(stream, delimiter='\t'))
    assert len(pairs) == 300 and len(evidence) == len(decisions) == 36
    reviewed = {}
    for row in decisions:
        index = int(row['id'])
        witness = evidence[index]
        assert index not in reviewed and witness['token'] == row['token']
        p = pairs[row['token']]
        assert p['audit_id'] == index and p['image'] == witness['image'] and (ROOT / witness['image']).is_file()
        assert p['recorded_future_xy_m'] == [pose[:2] for pose in witness['ego_poses_xyzw_quat'][16:]]
        assert any(c['camera'] == 'CAM_F0' and c['seconds_from_t0'] == 0 for c in witness['camera_sources'])
        entry = {'audit_id': index, 'token': row['token'], 'stratum': p['stratum'],
                 'image': witness['image'], 'evidence_note': row['evidence']}
        assert entry['evidence_note']
        for source in ('auto', 'super'):
            scores = {metric: int(row[f'{source}_{metric}']) for metric in RANGES}
            assert all(0 <= score <= RANGES[metric] for metric, score in scores.items())
            assert row[f'{source}_note']
            entry[source] = scores | {'total': sum(scores.values()), 'note': row[f'{source}_note']}
        if p['super'] is None:
            assert entry['super']['total'] == 0
        diff = entry['super']['total'] - entry['auto']['total']
        entry['delta'] = diff
        entry['preference'] = 'super' if diff >= 5 else 'auto' if diff <= -5 else 'close'
        reviewed[index] = entry
    assert reviewed.keys() == evidence.keys()
    reviewed = [reviewed[i] for i in sorted(reviewed)]
    metrics = summarize_review(reviewed)
    write(ROOT / 'review-accepted.json', {
        'status': 'PASS', 'phase': 'same-token-navtrain-coc', 'cases': len(pairs),
        'manifest_sha256': sha256((ROOT / 'manifest.json').read_bytes()).hexdigest(),
        'paired_label_sha256': sha256(raw_pairs.read_bytes()).hexdigest(),
        'manual': metrics, 'reviews': reviewed,
    })
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


def summarize_review(reviewed):
    metrics = {}
    for subgroup in ('all', 'random', 'targeted'):
        rows = [r for r in reviewed if subgroup == 'all' or (r['stratum'] == 'random') == (subgroup == 'random')]
        metrics[subgroup] = {
            'n': len(rows), 'preference': dict(Counter(r['preference'] for r in rows)),
            'auto': {key: round(mean(r['auto'][key] for r in rows), 3) for key in (*RANGES, 'total')},
            'super': {key: round(mean(r['super'][key] for r in rows), 3) for key in (*RANGES, 'total')},
            'delta': round(mean(r['delta'] for r in rows), 3),
            'score_at_least_85': {source: sum(r[source]['total'] >= 85 for r in rows) for source in ('auto', 'super')},
        }
    return metrics


if __name__ == '__main__':
    review()
