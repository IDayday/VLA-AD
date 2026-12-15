"""Verify full HUGSIM coverage for the replacement reference and release qualified NavHard scoring."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np

from anchor_hug import ADMISSION, CONTROLLER, NODE, ROSTER, ROOT, RUNTIME, RULES, SELECTION, TASK, hug
from hug_panel_audit import measured_motion
from hug_panel_replication import paired
from hug_search import PRIMARY, digest, read, unchanged
from hug_pairs import load


REFERENCES = (PRIMARY, 'target-v2-e80-a50', 'compact-nominee', 'expert')
OUT = ROOT / 'hug-full-accepted.json'


def audit(name):
    selection = read(SELECTION)
    if selection['full_nomination'] != name:
        raise ValueError('Unexpected replacement reference full nomination')
    arm = 'anchor-' + name
    roster_path = Path(hug.simulator_run.POPULATION)
    tested = read(ROSTER)
    if tested['full'] != digest(roster_path):
        raise ValueError('Full roster differs from the fixed replacement-reference study')
    corpus = {r['scenario_id']: r for r in read(roster_path)}
    panel = {r['scenario_id']: r for r in tested['scenes']}
    keys = sorted(corpus)
    outside = [token for token in keys if token not in panel]
    if len(keys) != 436 or len(panel) != 32 or len(outside) != 404 or not set(panel).issubset(keys):
        raise ValueError('Native HUGSIM population and target-selected subset changed')

    policies = (arm, *REFERENCES)
    accepted, motion = {}, {}
    for actor in policies:
        folder = RUNTIME / actor / 'full'
        accepted[actor] = load(CONTROLLER, actor, folder, folder / 'complete.json')
        episodes = accepted[actor]['episodes']
        if set(episodes) != set(keys) or any(episodes[k]['reconstruction'] != corpus[k]['reconstruction'] for k in keys):
            raise ValueError('Matched full episode identities differ')
        with ThreadPoolExecutor(8) as workers:
            values = list(workers.map(measured_motion, (folder / 'episodes' / actor / k / 'EDGE_TRACE.json' for k in keys)))
        if any(value is None for value in values):
            raise ValueError('Missing actual executed HUGSIM trace')
        motion[actor] = dict(zip(keys, values, strict=True))
    episodes = {k: val['episodes'] for k, val in accepted.items()}
    checkpoints = ('first', 'scenario', 'seed', 'session_seed', 'reconstruction')
    if any(len({tuple(episodes[a][k][field] for field in checkpoints) for a in policies}) != 1 for k in keys):
        raise ValueError('Different initial observations or simulator seeds before any action')

    def group(subset):
        arms = {}
        for actor in policies:
            series = [episodes[actor][key]['metrics'] for key in subset]
            traces = [motion[actor][key] for key in subset]
            arms[actor] = {'metrics': {k: float(np.mean([x[k] for x in series])) for k in series[0]},
                           'actual_speed': {k: float(np.mean([x[k] for x in traces])) for k in ('low_rate', 'reverse_rate')},
                           'sustained_low_intervals': sum(x['sustained_low_intervals'] for x in traces),
                           'resumed_forward_intervals': sum(x['resumed_forward_intervals'] for x in traces)}
        contrast = {}
        for ref in REFERENCES:
            different = paired(episodes, arm, ref, subset)
            route, quality = [], []
            for key in subset:
                a = episodes[arm][key]['metrics']
                b = episodes[ref][key]['metrics']
                route.append(.5 * (a['rc'] - b['rc']) * (a['pdms'] + b['pdms']))
                quality.append(.5 * (a['pdms'] - b['pdms']) * (a['rc'] + b['rc']))
                if abs(route[-1] + quality[-1] - (a['hdscore'] - b['hdscore'])) > 1.e-7:
                    raise ValueError('Failed native HD algebra')
            contrast[ref] = {**different, 'route_contribution': float(np.mean(route)),
                             'quality_contribution': float(np.mean(quality))}
        return {'scenes': len(subset), 'reconstructions': len({corpus[k]['reconstruction'] for k in subset}),
                'hd': arms[arm]['metrics']['hdscore'], 'arms': arms, 'contrasts': contrast}

    full = group(keys)
    if full['reconstructions'] != 81 or full['scenes'] != 436:
        raise ValueError('Incorrect full physical population')
    full_dir = RUNTIME / arm / 'full'
    native = full_dir / 'complete.json'
    if abs(read(native)['scores']['hdscore'] - full['hd']) > 1.e-9:
        raise ValueError('Full SHA receipt does not match raw scenario uniform average')
    stage = RUNTIME / arm / 'gate'
    old = load_panel(stage, arm, panel, episodes[arm])
    roles = read(ADMISSION)['nominated'][name]
    policy = TASK / 'runtime/edge-evening/policies' / arm / 'policy.json'
    parity = read(ROOT / 'hug-proofs' / (name + '.json'))
    nav_plan = ROOT / 'NAVTEST' / (name + '.json')
    if digest(policy) != parity['checkpoint'] or not roles or any(
        row['forecast_sha256'] != digest(nav_plan) or row['native_receipt_sha256'] != digest(TASK / row['native_receipt'])
        for row in roles.values()
    ):
        raise ValueError('Qualified NAV actor binding changed')
    datasets = sorted({r['dataset'] for r in corpus.values()})
    accepted_by_source = {s: group([k for k in keys if corpus[k]['dataset'] == s]) for s in datasets}
    rest_by_source = {s: group([k for k in outside if corpus[k]['dataset'] == s]) for s in datasets}
    receipt = {'strategy': name, 'formal_native_sha256': digest(native), 'rule': RULES[name], 'NAVTEST': roles,
               'policy_sha256': digest(policy), 'nominated_by': digest(SELECTION), 'threshold_met': full['hd'] >= .45,
               'full': full, 'by_source': accepted_by_source, 'outside_panel_404': group(outside),
               'outside_panel_by_source': rest_by_source, '32_repeated_full_runs': group(sorted(panel)),
               '32_original_selection_panel': old, 'native_controls': {n: accepted[n]['proof'] for n in REFERENCES}}
    unchanged(OUT, receipt)
    print(name, full['hd'], receipt['outside_panel_404']['hd'], receipt['threshold_met'], flush=True)
    return receipt


def load_panel(stage, arm, panel, full):
    from hug_pairs import episode

    raw = {}
    native = stage / 'complete.json'
    if read(native)['scenes'] != 32:
        raise ValueError('Original selection panel incomplete')
    for key in panel:
        token, result = episode(stage / 'episodes' / arm / key / 'accepted.json')
        keep = ('first', 'scenario', 'seed', 'session_seed', 'reconstruction')
        if token != key or any(result[k] != full[key][k] for k in keep):
            raise ValueError('Original and repeated scenes do not share an initial state')
        raw[key] = result['metrics']['hdscore']
    return {'scenes': len(raw), 'native_sha256': digest(native), 'per_episode_hd': raw,
            'score_mean': float(np.mean(list(raw.values()))),
            'replay_max_hd_difference': max(abs(raw[k] - full[k]['metrics']['hdscore']) for k in raw)}


def submit_navhard(name):
    job = 'c4-e4-anchor-navhard-' + name
    record = TASK / 'records/edge-cluster/tasks' / (job + '.json')
    if record.is_file():
        return
    command = [sys.executable, '-B', 'src/edge_cluster/submit.py', job, '--job', NODE,
               '--group', 'c4-vla1202-anchor-navhard', '--gpus', '0', '--cpus', '16', '--mem-gb', '45',
               '--priority', '-33', '--require-input', str(OUT.relative_to(TASK))]
    for code in ('anchor_navhard.py', 'navhard_after_hug.py', 'anchor_explore.py', 'readout.py'):
        command.extend(['--code', 'src/edge_target_explore/' + code])
    command.extend(['--code', 'src/score_policies.py', '--', '{python}', '-Bu', 'src/edge_target_explore/anchor_navhard.py', name])
    subprocess.run(command, check=True, cwd=TASK, stdout=subprocess.DEVNULL)
    print(job, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=RULES)
    name = p.parse_args().name
    if audit(name)['threshold_met']:
        submit_navhard(name)
