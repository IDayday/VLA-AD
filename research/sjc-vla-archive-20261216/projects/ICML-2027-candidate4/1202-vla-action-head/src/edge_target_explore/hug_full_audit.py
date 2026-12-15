"""Accept one nominated HUGSIM run and compare motions in its four source datasets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from hug_panel import CONTROLLER, TASK, hug
from hug_panel_audit import measured_motion
from hug_search import OFF, PRIMARY, ROOT, RUNTIME, digest, episode, read, unchanged


REFERENCES = (PRIMARY, 'expert', 'compact-nominee', 'local-same-epsilon-hard')


def audit(names):
    selection_path = ROOT / 'hug-panel-selection.json'
    selection = read(selection_path)
    if any(name not in selection['full_nominations'] for name in names):
        raise ValueError('Full HUGSIM evaluation is limited to the registered nominations')
    roster_path = Path(hug.simulator_run.POPULATION)
    if digest(roster_path) != read(ROOT / 'hug-panel.json')['frozen_full_roster']:
        raise ValueError('The full HUGSIM roster changed after panel registration')
    roster = {row['scenario_id']: row for row in read(roster_path)}
    domains = {row['dataset'] for row in roster.values()}
    if len(roster) != 436 or len(domains) != 4 or len({r['reconstruction'] for r in roster.values()}) != 81:
        raise ValueError('Incomplete HUGSIM reconstruction or source coverage')

    targets = tuple('target-' + name for name in names)
    policies = (*targets, *REFERENCES)
    receipts = {}
    for arm in policies:
        proof = RUNTIME / arm / 'full' / 'complete.json'
        raw = read(proof)
        if (raw['controller'], raw['scenes']) != (CONTROLLER, len(roster)):
            raise ValueError(f'Invalid native aggregate for {arm}')
        receipts[arm] = digest(proof)

    def aligned(token):
        expected = roster[token]
        observed = {}
        identity = set()
        for arm in policies:
            home = RUNTIME / arm / 'full' / 'episodes' / arm / token
            known, result = episode(home / 'accepted.json')
            if (known != token or result['reconstruction'] != expected['reconstruction']
                    or result['controller'] != CONTROLLER or result['session_seed'] != 20261122):
                raise ValueError(f'Wrong native episode for {arm} on {token}')
            identity.add((result['first'], result['scenario'], result['seed'], result['reconstruction']))
            motion = measured_motion(home / 'EDGE_TRACE.json')
            if motion is None:
                raise ValueError(f'Missing executed trajectory for {arm} on {token}')
            observed[arm] = result['metrics'], motion
        if len(identity) != 1:
            raise ValueError(f'Different initial camera/state/seeds on {token}')
        return observed

    with ThreadPoolExecutor(10) as workers:
        all_rows = dict(zip(roster, workers.map(aligned, roster), strict=True))
    report = {}
    metrics = ('hdscore', 'rc', 'pdms', 'nc', 'dac', 'ttc', 'c')
    for domain in ['complete', *sorted(domains)]:
        selected = [key for key, row in roster.items() if domain == 'complete' or row['dataset'] == domain]
        summaries = {}
        for arm in policies:
            pairs = [all_rows[key][arm] for key in selected]
            measured = [motion for _, motion in pairs]
            mean = {metric: float(np.mean([scores[metric] for scores, _ in pairs])) for metric in metrics}
            actual = {field: float(np.mean([m[field] for m in measured])) for field in ('low_rate', 'reverse_rate')}
            actual.update({field: sum(m[field] for m in measured) for field in
                           ('executed_steps', 'sustained_low_intervals', 'resumed_forward_intervals')})
            difference = {}
            for ref in REFERENCES:
                terms = []
                for key in selected:
                    a, b = all_rows[key][arm][0], all_rows[key][ref][0]
                    route = .5 * (a['rc'] - b['rc']) * (a['pdms'] + b['pdms'])
                    quality = .5 * (a['pdms'] - b['pdms']) * (a['rc'] + b['rc'])
                    hd = a['hdscore'] - b['hdscore']
                    if abs(route + quality - hd) > 1e-7:
                        raise ValueError('HD cannot be reconstructed from native route completion and PDMS')
                    terms.append((hd, route, quality))
                difference[ref] = dict(zip(('hd', 'route', 'motion_quality'), np.mean(terms, axis=0).tolist(), strict=True))
            summaries[arm] = {'mean': mean, 'executed_motion': actual, 'difference_vs': difference}
        report[domain] = {'episodes': len(selected), 'reconstructions': len({roster[k]['reconstruction'] for k in selected}),
                          'strategies': summaries}

    native_identity = {}
    for name in names:
        arm = 'target-' + name
        lock_path = ROOT / 'hug-locks' / arm / 'full.json'
        lock = read(lock_path)
        forecasts = {}
        for protocol, entry in lock['role_eligible'].items():
            row = read(OFF / (protocol + '-ledger.json'))['target_search'][name]
            if (row['value'] != entry['score'] or digest(TASK / entry['receipt']) != entry['sha256']
                    or digest(OFF / (name + '.json')) != row['forecast_sha256']):
                raise ValueError('The qualified NAVTEST command differs from the HUGSIM policy lock')
            forecasts[protocol] = row
        if not forecasts:
            raise ValueError('An exploratory model must establish at least one exact A/B NAVTEST identity')
        native_identity[arm] = {'full_policy_lock': digest(lock_path), 'NAVTEST': forecasts}

    stem = '--'.join(names)
    path = ROOT / 'hug-full-audit' / (stem + '.json')
    unchanged(path, {'controller': CONTROLLER, 'roster': digest(roster_path), 'selection': digest(selection_path),
                     'native_receipts': receipts, 'eligibility': native_identity, 'motion_and_scores': report})
    print({arm: report['complete']['strategies'][arm]['mean']['hdscore'] for arm in targets}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='+')
    audit(parser.parse_args().names)
