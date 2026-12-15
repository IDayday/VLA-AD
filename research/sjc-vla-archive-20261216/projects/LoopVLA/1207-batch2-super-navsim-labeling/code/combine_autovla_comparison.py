"""Verify the frozen rounds and summarize all 600 paired labels."""
from collections import Counter
from hashlib import sha256
import json

from accept_autovla_comparison import summarize_review
from autovla_comparison import summarize_pairs
from select_autovla_comparison import EXTENSION, PRIMARY, read, write


def checked_round(folder):
    receipt = read(folder / 'review-accepted.json')
    manifest = (folder / 'manifest.json').read_bytes()
    archive = (folder / 'paired-labels.jsonl').read_bytes()
    assert receipt['status'] == 'PASS' and receipt['cases'] == 300 and len(receipt['reviews']) == 36
    assert sha256(manifest).hexdigest() == receipt['manifest_sha256']
    assert sha256(archive).hexdigest() == receipt['paired_label_sha256']
    pairs = [json.loads(line) for line in archive.splitlines()]
    assert len(pairs) == 300
    for source_row, pair in zip(json.loads(manifest), pairs, strict=True):
        assert all(pair[key] == value for key, value in source_row.items())
    return receipt, pairs, archive


def main():
    first, initial_pairs, original = checked_round(PRIMARY)
    second, added_pairs, expansion = checked_round(EXTENSION)
    initial_source = read(PRIMARY / 'cohort.json')
    added_source = read(EXTENSION / 'cohort.json')
    assert initial_source['autovla_source_sha256'] == added_source['autovla_source_sha256']
    assert added_source['prior_manifest_sha256'] == first['manifest_sha256']

    pairs = initial_pairs + added_pairs
    tokens = {row['token'] for row in pairs}
    reviews = first['reviews'] + second['reviews']
    assert len(pairs) == len(tokens) == 600 and [r['paired_id'] for r in pairs] == list(range(1, 601))
    assert all(row['split'] == 'TRAIN' and row['status'] == 'ready' for row in pairs)
    assert len({r['token'] for r in reviews}) == 72 and [r['audit_id'] for r in reviews] == list(range(1, 73))
    assert sum(r['stratum'] == 'random' for r in pairs) == 300
    assert sum(r['stratum'] == 'random' for r in reviews) == 24
    for row in reviews:
        if row['audit_id'] > 36:
            row['image'] = f"{EXTENSION.name}/{row['image']}"

    archive = original + expansion
    destination = PRIMARY / 'paired-labels-600.jsonl'
    temporary = destination.with_suffix('.tmp')
    temporary.write_bytes(archive)
    temporary.replace(destination)
    summary = {
        'status': 'PASS', 'cases': len(tokens), 'labeled': sum(p['super'] is not None for p in pairs),
        'paired_label_sha256': sha256(archive).hexdigest(),
        'round_manifest_sha256': [first['manifest_sha256'], second['manifest_sha256']],
        'cohort': dict(Counter(r['stratum'] for r in pairs)),
        'pose_sources': dict(Counter(r['trajectory_source'] for r in pairs)),
        'logs': len({r['log_name'] for r in pairs}), 'sessions': len({r['session'] for r in pairs}),
        'audit_sessions': len({r['session'] for r in pairs if 'audit_id' in r}),
        'manual': summarize_review(reviews), 'round_manual': [first['manual'], second['manual']],
        'text': summarize_pairs(pairs), 'reviews': reviews,
    }
    write(PRIMARY / 'comparison-600.json', summary)
    print(json.dumps({key: val for key, val in summary.items() if key != 'reviews'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
