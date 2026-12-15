"""Accept the paired SFT Auto-labeling audit without modifying the released-model baseline."""
from collections import Counter
import csv
import hashlib
import json
from statistics import mean, median

from accept_autolabel_review import FIELDS, GATES, THRESHOLD
from full_navtest import read, utc
from navtest_sft_paired import BASE, OUTPUT
from prepare import write_json


def review():
    cohort = [json.loads(line) for line in (BASE / 'planning-autolabel-review.jsonl').read_bytes().splitlines()]
    inference = read(OUTPUT / 'inference-accepted.json')
    assert (inference['status'], inference['scenes']) == ('PASS', len(cohort))
    with (OUTPUT / 'review-decisions.tsv').open() as stream:
        decisions = list(csv.DictReader(stream, dialect='excel-tab'))
    manual = {int(row['id']): row for row in decisions}
    assert len(manual) == len(decisions)
    pairs, used = [], set()
    for reference in cohort:
        token = reference['token']
        previous = reference['review']
        ident = previous['audit_id']
        sample = read(OUTPUT / 'samples' / f'{token}.json')
        new = sample['annotation']
        old = reference['official_auto_labeling']
        valid = sample['status'] == 'PASS'
        if valid:
            assert set(new['coc']) == set(FIELDS) and new['coc']['chain_of_causation']
            initial_seed = new['seed'] - new['generation_attempts'] + 1
        else:
            assert sample['status'] == 'FORMAT_FAILED' and len(new['raw_attempts']) == 3
            initial_seed = new['initial_seed']
        if (token, old['conditioning'], old['camera_paths_by_frame']) != (
                new['token'], new['conditioning'], new['camera_paths_by_frame']):
            raise ValueError(f'Input conditions differ for {token}')
        if initial_seed != old['seed'] - old['generation_attempts'] + 1:
            raise ValueError(f'Initial per-token seed differs for {token}')
        equal = valid and new['coc'] == old['coc']
        if not valid:
            decision = {'motion': 0, 'grounding': 0, 'causality': 0, 'gate': 'format_failed',
                        'review_evidence': '三次官方重试均未产生可用的结构化因果链。', 'method': 'official_format_check'}
        elif equal and ident not in manual:
            decision = {key: previous[key] for key in ('motion', 'grounding', 'causality', 'gate', 'review_evidence')}
            decision['method'] = 'identical_fields'
        else:
            row = manual[ident]
            used.add(ident)
            decision = {key: float(row[key]) for key in ('motion', 'grounding', 'causality')}
            assert all(0 <= decision[key] <= bound for key, bound in (('motion', 40), ('grounding', 35), ('causality', 20)))
            assert row['gate'] in GATES and row['evidence'].strip()
            decision.update(gate=row['gate'], review_evidence=row['evidence'], method='visual_review')
        structure = 1 + sum(bool(v) for v in new['coc'].values()) if valid else 0
        score = sum(decision[key] for key in ('motion', 'grounding', 'causality')) + structure
        decision.update(structure=structure, score=score, eligible=score >= THRESHOLD and decision['gate'] == 'clear')
        pairs.append({'token': token, 'audit_id': ident, 'baseline_planning_group': previous['performance'],
                      'valid_sft_label': valid, 'same_coc_fields': equal,
                      'same_raw_text': valid and new['raw_text'] == old['raw_text'],
                      'released_label': old, 'sft_label': new, 'released_review': previous, 'sft_review': decision,
                      'recorded_future': reference['recorded_future'], 'delta': score - previous['score']})
    assert used == set(manual), 'At least one manual decision was not used'

    def summarize(rows):
        prev = [row['released_review'] for row in rows]
        curr = [row['sft_review'] for row in rows]
        valid_pairs = [row for row in rows if row['valid_sft_label']]
        return {'count': len(rows), 'baseline_mean': mean(r['score'] for r in prev),
                'sft_mean': mean(r['score'] for r in curr), 'mean_delta': mean(r['delta'] for r in rows),
                'median_delta': median(r['delta'] for r in rows),
                'baseline_eligible': sum(r['eligible'] for r in prev), 'sft_eligible': sum(r['eligible'] for r in curr),
                'up': sum(r['delta'] > 0 for r in rows), 'down': sum(r['delta'] < 0 for r in rows),
                'same': sum(r['delta'] == 0 for r in rows),
                'newly_eligible': sum(not a['eligible'] and b['eligible'] for a, b in zip(prev, curr, strict=True)),
                'no_longer_eligible': sum(a['eligible'] and not b['eligible'] for a, b in zip(prev, curr, strict=True)),
                'baseline_gates': dict(Counter(r['gate'] for r in prev)), 'sft_gates': dict(Counter(r['gate'] for r in curr)),
                'same_fields': sum(r['same_coc_fields'] for r in rows), 'same_raw': sum(r['same_raw_text'] for r in rows),
                'sft_valid_labels': len(valid_pairs), 'sft_format_failures': len(rows) - len(valid_pairs),
                'valid_paired_means': [mean(r[k]['score'] for r in valid_pairs) for k in ('released_review', 'sft_review')]
                                      if valid_pairs else None,
                'dimensions': {key: [mean(r[key] for r in prev), mean(r[key] for r in curr)]
                               for key in ('motion', 'grounding', 'causality', 'structure')}}

    archive = OUTPUT / 'paired-label-review.jsonl'
    temp = archive.with_suffix('.tmp')
    with temp.open('w') as stream:
        for row in pairs:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(archive)
    failures = [row['sft_label'] for row in pairs if not row['valid_sft_label']]
    retries = [text for label in failures for text in label['raw_attempts']]
    result = {'status': 'PASS', 'time': utc(), 'overall': summarize(pairs), 'threshold': THRESHOLD,
              'manual_count': len(used), 'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
              'format_diagnostics': {'failed_attempts': len(retries),
                                     'attempts_with_future_start': sum('<|traj_future_start|>' in text for text in retries),
                                     'blank_attempts': sum(not text.strip() for text in retries),
                                     'all_retries_invalid_json': sum(label['error'].count('did not contain a JSON object') == 3
                                                                     for label in failures)},
              'by_baseline_planning_group': {key: summarize([row for row in pairs if row['baseline_planning_group'] == key])
                                             for key in ('failed', 'successful', 'intermediate')}}
    write_json(OUTPUT / 'review-accepted.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    review()
