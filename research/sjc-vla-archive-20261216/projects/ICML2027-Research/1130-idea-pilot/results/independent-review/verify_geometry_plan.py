"""Replay an already-fixed privileged query schedule after native-board acceptance."""

import json
import sys

import numpy as np

from geometry_plan import OUT, RESULTS, sha


def read(p):
    return json.loads(p.read_text())


def verify(menu):
    shared = menu != 'confirm8'
    board = RESULTS / 'world-bit-transport' / menu if shared else RESULTS / 'world-bit-confirm'
    acceptance = board / 'acceptance.json'
    if not acceptance.exists():
        print(menu, 'pending native acceptance')
        return
    assert read(acceptance)['status'] == 'accepted'
    plan_file = OUT / (menu + '-geometry-plan.json')
    plan = read(plan_file)
    assert sha(plan_file) == read(OUT / (menu + '-geometry-timing.json'))['plan_sha256']
    assert all(sha(RESULTS / f) == signature for f, signature in plan['inputs'].items())
    assert sha(OUT / 'geometry_plan.py') == plan['code_sha256']
    native_file = board / 'label-parity.json'
    gold = {}
    for y in read(native_file):
        if not shared and y['strategy'] != 'exhaustive':
            continue
        key = y['id'], y['canonical_action'], y['world']
        bit = y['exhaustive' if shared else 'independent_native_bit']
        assert type(bit) is bool
        if key in gold:
            assert gold[key] == bit
        gold[key] = bit
    # This archived direct-physics table enters only here, after the requests
    # and all per-action foreground predictions have been fixed in a separate file.
    physics = np.load(RESULTS / 'motion-label-transport/blind54/verified-contacts.npz')
    translate = {'native_il': 'il_native', 'native_rl': 'rl_native',
                 'retimed_alpha_065': 'il_alpha_065', 'retimed_alpha_025': 'il_alpha_025',
                 'retimed_alpha_040': 'rl_alpha_040'}
    rows, used = [], set()
    for case in plan['rows']:
        ident = case['id']
        fg = np.array(case['foreground'], dtype=bool)
        i = physics['id'].tolist().index(ident)
        names = physics['actions'].tolist()
        js = [names.index(translate.get(a, a)) for a in case['actions']]
        assert np.array_equal(fg, (physics['actual'][i] == 1)[:, js])
        requests, completed = [], {}
        for a, name in enumerate(case['actions']):
            ask = case['query_world_per_action'][a]
            b = False
            if ask is not None:
                assert not fg[ask, a]
                key = (ident, name, plan['world_order'][ask])
                b = gold[key]
                requests.append(dict(action=name, world=key[-1], background_failed=b))
            else:
                assert fg[:, a].all()
            for w, world in enumerate(plan['world_order']):
                completed[ident, name, world] = bool(fg[w, a]) or b
        errors = sum(gold[k] != bit for k, bit in completed.items())
        assert not used.intersection(completed)
        used.update(completed)
        rows.append(dict(id=ident, group=case['group'], exhaustive_unique_slots=len(completed),
                         privileged_queries=len(requests), bg_failures_revealed=sum(x['background_failed'] for x in requests),
                         label_mismatches=errors, queried=requests))
    assert used == set(gold)
    total = lambda k: sum(r[k] for r in rows)
    report = dict(mode='sealed native bit replay; no fresh simulator calls or measured native strategy wall time',
                  menu=menu, plan_sha256=sha(plan_file), acceptance_sha256=sha(acceptance), native_labels_sha256=sha(native_file),
                  complete_cases=len(rows), unique_slots=total('exhaustive_unique_slots'),
                  privileged_queries=total('privileged_queries'), label_mismatches=total('label_mismatches'),
                  background_failures_revealed=total('bg_failures_revealed'), cases=rows)
    with (OUT / (menu + '-geometry-replay.json')).open('w') as out:
        json.dump(report, out, indent=2)
    print(menu, report['privileged_queries'], report['unique_slots'], report['label_mismatches'], report['background_failures_revealed'])


if __name__ == '__main__':
    for name in sys.argv[1:]:
        verify(name)
