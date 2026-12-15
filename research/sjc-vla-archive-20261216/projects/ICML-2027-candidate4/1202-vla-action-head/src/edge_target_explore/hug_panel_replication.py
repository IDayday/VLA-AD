"""Compare the gate and full runs of one identical HUGSIM policy on the 16 repeated cases."""

import argparse

import numpy as np

from hug_search import PRIMARY, ROOT, RUNTIME, TASK, digest, episode, read, unchanged


DIRECT = 'compact-nominee'


def paired(episodes, target, reference, keys):
    target_rows, reference_rows = episodes[target], episodes[reference]
    rec, index, counts = np.unique([target_rows[k]['reconstruction'] for k in keys], return_inverse=True, return_counts=True)
    if any(any(target_rows[k][field] != reference_rows[k][field] for field in ('first', 'scenario', 'seed', 'reconstruction'))
           for k in keys):
        raise ValueError('Pairing changed between accepted native episodes')
    values = np.array([target_rows[k]['metrics']['hdscore'] - reference_rows[k]['metrics']['hdscore'] for k in keys])
    draws = np.random.default_rng(271160).multinomial(len(rec), np.full(len(rec), 1 / len(rec)), size=10000)
    clustered = (draws @ np.bincount(index, weights=values)) / (draws @ counts)
    return {'scenes': len(keys), 'reconstructions': len(rec), 'difference': float(values.mean()),
            'ci95': np.quantile(clustered, [.025, .975]).tolist()}


def replicate(name):
    selection_path = ROOT / 'hug-panel-selection.json'
    selection = read(selection_path)
    if name not in selection['full_nominations']:
        raise ValueError('Use a completed member of the originally selected panel')
    arm = 'target-' + name
    gate, full = (RUNTIME / arm / p for p in ('gate', 'full'))
    protocols = [read(p / 'protocol.json') for p in (gate, full)]
    changed = [k for k in protocols[0] if protocols[0][k] != protocols[1][k]]
    if changed != ['gate_cases']:
        raise ValueError('The repeated scenarios must use the same policy and simulator configuration')
    panel = selection['scenes']
    if len(panel) != 16:
        raise ValueError('The fixed panel must contain sixteen episodes')
    result = {}
    for token in panel:
        leaves = [d / 'episodes' / arm / token for d in (gate, full)]
        accepted = [episode(p / 'accepted.json')[1] for p in leaves]
        if any(accepted[0][k] != accepted[1][k] for k in ('first', 'scenario', 'seed', 'session_seed', 'reconstruction')):
            raise ValueError('Repeated initial identities changed')
        a, b = [read(p / 'EDGE_TRACE.json')['steps'] for p in leaves]
        if a[0] != b[0]:
            raise ValueError('First raw observation or executed command materially differs')
        divergent = next(((i, g, f) for i, (g, f) in enumerate(zip(a, b)) if g != f), None)
        row = {'gate_hd': accepted[0]['metrics']['hdscore'], 'full_hd': accepted[1]['metrics']['hdscore'],
               'gate_steps': len(a), 'full_steps': len(b), 'first_different_step': None}
        if divergent is not None:
            step, g, f = divergent
            row.update(first_different_step=step, different_fields=[k for k in g if g[k] != f[k]],
                       first_aux_maximum_absolute_difference=float(np.max(np.abs(np.array(g['aux']) - f['aux']))),
                       first_plan_xy_maximum_absolute_difference_m=float(np.max(np.abs(np.array(g['native_plan'])[:, :2] - np.array(f['native_plan'])[:, :2]))))
        result[token] = row

    scorecard = TASK / 'results/evening-scorecard/hugsim/episodes' / full.parents[1].name
    policies = {k: read(scorecard / (k + '.json')) for k in (arm, PRIMARY, DIRECT)}
    if any(policies[k]['proof'] != digest(RUNTIME / k / 'full/complete.json') for k in policies):
        raise ValueError('Different accepted full populations')
    episodes = {k: record['episodes'] for k, record in policies.items()}
    complete = sorted(episodes[arm])
    other = [key for key in complete if key not in panel]
    if len(complete) != 436 or len(other) != 420:
        raise ValueError('Changed HUGSIM coverage')
    contrasts = {k: {s: paired(episodes, arm, k, keys) for s, keys in
                    (('full', complete), ('panel_cases_full_run', panel), ('other_full_run_cases', other))}
                 for k in (PRIMARY, DIRECT)}
    boot = {'selection': digest(selection_path), 'different_protocol_fields': changed,
            'hugsim_gate': digest(gate / 'complete.json'), 'hugsim_full': digest(full / 'complete.json'),
            'scope': '16 stage reruns with the same first capture and initial command, plus matched full native contrasts. The additional 420 cases did not participate in this 16-case selection.',
            'repeated_episodes': result, 'contrasts': contrasts}
    unchanged(ROOT / 'hug-panel-replication' / (name + '.json'), boot)
    print(name, contrasts, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('strategy')
    replicate(p.parse_args().strategy)
