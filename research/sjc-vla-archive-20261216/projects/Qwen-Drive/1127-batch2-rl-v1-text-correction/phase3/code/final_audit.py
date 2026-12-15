"""Index the independent reviews of the published labels and exact selected wording."""
from collections import Counter
from base import WORK3, read, write


def audit(rows, pairs):
    audit_dir = WORK3 / 'audit'
    style_rows = {}
    final_labels = {row['token']: row['label'] for row in rows}
    primary_d = set()
    for row in rows:
        token = row['token']
        primary = read(WORK3 / 'reviews' / str(row['group']) / f'{token}.json')
        if primary['label'] == 'D':
            primary_d.add(token)
        if not row['accepted']:
            continue
        folder = 'style-root' if row['group'] <= 4 else 'style'
        path = audit_dir / folder / f'{token}.json'
        check = read(path)
        chosen = pairs[token]['chosen']
        style = chosen['style']
        assert check['path'] == chosen['path'] and all(check[k] == style[k] for k in ('original', 'corrected')), token
        verdict = check.get('semantic_status', check.get('verdict'))
        assert verdict in ('supported', 'supported_with_context_loss') and not check.get('unsupported_claims'), token
        style_rows[token] = {'source': str(path), 'semantic_status': verdict, **style}
    assert set(style_rows) == set(pairs)
    write(audit_dir / 'style-index.json', style_rows)
    specialized = {}
    transitions = Counter()
    for path in (audit_dir / 'specialist').glob('*.json'):
        token = path.stem
        adjudication = read(path)
        assert final_labels[token] == adjudication['label'], token
        transitions[(adjudication['prior_label'], adjudication['label'])] += 1
        specialized[token] = str(path)
    all_d = primary_d | {token for token, label in final_labels.items() if label == 'D'}
    assert all_d.issubset(specialized), all_d - specialized.keys()
    spots = {p.stem: read(p)['verdict'] for p in (audit_dir/'spot').glob('*.json')}
    assert set(spots) <= final_labels.keys()
    data = {'specialist_count':len(specialized),'primary_d':len(primary_d),'final_d':sum(v=='D' for v in final_labels.values()),
            'transitions':{f'{a}→{b}':v for (a,b),v in sorted(transitions.items())},
            'specialist_records':specialized,'spot_count':len(spots),'initial_spot_verdicts':Counter(spots.values()),
            'style_records': len(style_rows),'contexts_flagged': [t for t,v in style_rows.items() if v['semantic_status']=='supported_with_context_loss']}
    write(audit_dir/'final.json',data)
    return data
