"""Admit verified single- or three-head behavior references to the second real HUGSIM panel."""

import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from anchor_explore import ANCHORS, OLD, PACKAGE, ROOT, RULES, TASK, digest, read, source, unchanged
from hug_panel import CONTROLLER, HOME, hug
from hug_search import PRIMARY, RUNTIME, episode


GROUP = 'c4-vla1202-anchor-hug'
NODE = 'dlc1y655hnd6ohva'
PROGRAM = Path(__file__)
ACTOR = PROGRAM.with_name('anchor_actor.py')
ROSTER = ROOT / 'hug-roster.json'
ADMISSION = ROOT / 'hug-nominations.json'
SELECTION = ROOT / 'hug-panel-acceptance.json'


def roster():
    previous = read(OLD / 'hug-panel.json')
    all_cases = Path(hug.simulator_run.POPULATION)
    if digest(all_cases) != previous['frozen_full_roster']:
        raise ValueError('HUGSIM full population has changed')
    old_recon = {r['reconstruction'] for r in previous['scenes']}
    sources = defaultdict(lambda: defaultdict(list))
    for row in read(all_cases):
        if row['reconstruction'] not in old_recon:
            sources[row['dataset']][row['mode'].rsplit('_', 1)[0]].append(row)

    def order(r):
        return hashlib.sha256(('c4-replace-behavior-271443:' + r['scenario_id']).encode()).hexdigest()

    selected, seen = [], set()
    for collection in sources.values():
        for rows in collection.values():
            rows.sort(key=order)
        local = []
        while len(local) < 8:
            count = len(local)
            for bucket in sorted(collection):
                remaining = [r for r in collection[bucket] if r['reconstruction'] not in seen]
                if remaining and len(local) < 8:
                    pick = remaining[0]
                    local.append(pick)
                    seen.add(pick['reconstruction'])
            if len(local) == count:
                raise ValueError('Unable to cover eight distinct new reconstructions per source')
        selected.extend(local)
    if len(selected) != 32 or len(sources) != 4:
        raise ValueError('Unexpected four-source held panel')
    unchanged(ROSTER, {'scenes': selected, 'full': digest(all_cases), 'excluded_first_panel': digest(OLD / 'hug-panel.json')})
    return selected


def model(name):
    cfg = RULES[name]
    files = {'base-predict': PACKAGE / 'predict.py', 'base-policy': PACKAGE / 'policy.json',
             'core': PACKAGE / 'edge_g2_core.py', 'readout': PROGRAM.with_name('readout.py')}
    weights = [source(tag) for tag in ANCHORS[cfg['reference']]]
    arm = 'anchor-' + name
    path = HOME / arm / 'policy.json'
    unchanged(path, {'rule': cfg, 'programs': {k: {'path': str(f.relative_to(TASK)), 'sha256': digest(f)} for k, f in files.items()},
                     'reference_weights': [{'path': record['weights'], 'sha256': record['sha256']} for record in weights]})
    unchanged(path.parent / 'hug-entry.json', {'kind': 'custom', 'method': arm, 'weights': str(path), 'weights_sha256': digest(path),
                                              'plugin': str(ACTOR), 'plugin_sha256': digest(ACTOR)})
    return arm, path


def nominate():
    roster()
    all_versions = {v: ROOT / 'NAVTEST' / f'{v}-ledger.json' for v in ('v1', 'v2')}
    eligible = defaultdict(dict)
    choices = []
    for v, p in all_versions.items():
        ledger = read(p)
        valid = {}
        for k, s in ledger['strategies'].items():
            if s['eligible']:
                eligible[k][v] = s
                valid[k] = s['value']
        if valid:
            choices.append(max(valid, key=valid.get))
    choices = list(dict.fromkeys(choices))
    if len(choices) == 1:
        another = {k: max(rows[v]['value'] - (94. if v == 'v1' else 92.) for v in rows)
                   for k, rows in eligible.items() if RULES[k]['reference'] != RULES[choices[0]]['reference']}
        if another:
            choices.append(max(another, key=another.get))
    selected = {name: eligible[name] for name in choices}
    output = {'nominated': selected, 'qualified': eligible, 'native_ledgers': {v: digest(p) for v, p in all_versions.items()},
              'panel': digest(ROSTER), 'choices': choices}
    unchanged(ADMISSION, output)
    print(choices, {n: {v: r['value'] for v, r in vv.items()} for n, vv in selected.items()}, flush=True)
    return choices


def proof(name):
    import torch
    from hug_readout import module

    arm, checkpoint = model(name)
    admitted = read(ADMISSION)['nominated'][name]
    forecast = ROOT / 'NAVTEST' / f'{name}.json'
    for row in admitted.values():
        if row['forecast_sha256'] != digest(forecast) or row['native_receipt_sha256'] != digest(TASK / row['native_receipt']):
            raise ValueError('Live replacement head authority does not match the complete native NAVTEST output')
    torch.set_num_threads(1)
    with np.load(PACKAGE / 'example-features.npz', allow_pickle=False) as p:
        keys = p['tokens'].tolist()
        features = [torch.from_numpy(p[k]) for k in ('z', 'query', 'aux')]
    reference = read(forecast)
    native = np.array([reference[key] for key in keys], dtype=np.float32)
    learned = module('edge_anchor_accepted', ACTOR).load_policy(checkpoint)(*features).numpy()
    difference = float(np.max(np.abs(native - learned)))
    if learned.shape != (len(keys), 8, 3) or difference > 1e-4:
        raise ValueError(f'Actor does not match full NAVTEST on the real engineered fixture: {name} {difference}')
    record = {'checkpoint': digest(checkpoint), 'actor': digest(ACTOR), 'max_error': difference, 'n': len(keys),
              'forecast': digest(forecast), 'authority': admitted}
    unchanged(ROOT / 'hug-proofs' / (name + '.json'), record)
    return arm


def accepted_summary(root, run, rows, devices):
    sys.path.append(str(hug.ALPA_SIM_CODE))
    from batch import check_case

    arm = next(iter(run['models']))
    card_ids = {read(root / f'worker-{r:03}' / (arm + '.device.json'))['uuid'] for r in range(devices)}
    if len(card_ids) != devices:
        raise ValueError('Incomplete physical card placement')
    scores = []
    for row in rows:
        result, accepted = hug.verify(root / 'episodes' / arm / row['scenario_id'], row, check_case, accept=False)
        if read(root / 'episodes' / arm / row['scenario_id'] / 'accepted.json') != accepted:
            raise ValueError('Native episode acceptance changed')
        scores.append(result['raw_official_scores'])
    metrics = {k: float(np.mean([s[k] for s in scores])) for k in ('hdscore', 'rc', 'nc', 'dac', 'ttc', 'c', 'pdms')}
    result = {'controller': CONTROLLER, 'arm': arm, 'stage': root.name, 'devices': devices, 'scenes': len(rows),
              'reconstructions': len({row['reconstruction'] for row in rows}), 'scores': metrics,
              'protocol_sha256': digest(root / 'protocol.json')}
    unchanged(root / 'complete.json', result)
    print(arm, root.name, len(rows), metrics, flush=True)


def launch(name, stage):
    qualified = read(ROOT / 'hug-proofs' / (name + '.json'))
    if stage == 'full' and read(SELECTION)['full_nomination'] != name:
        raise ValueError('Only the designated second-panel winner can enter 436')
    arm, path = model(name)
    if digest(path) != qualified['checkpoint'] or digest(ACTOR) != qualified['actor']:
        raise ValueError('Changed actor after live causal parity')
    selected = [row['scenario_id'] for row in roster()]
    with patch.object(hug, 'gate_roster', lambda: selected):
        root, config = hug.plan(CONTROLLER, arm, stage)
    count = len(hug.cases(config))
    if count != {'smoke': 1, 'gate': 32, 'full': 436}[stage]:
        raise ValueError('Unexpected real HUGSIM population')
    env = {'LD_LIBRARY_PATH': str(hug.GL) + ':' + os.environ.get('LD_LIBRARY_PATH', ''),
           'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    native = hug.simulator_run
    with (patch.dict(os.environ, env), patch.object(native, 'case_rows', hug.cases),
          patch.object(native, '__file__', str(PROGRAM)), patch.object(native, 'collect', accepted_summary)):
        native.launch(root)


def submit(name, stage):
    task = f'c4-e4-anchor-hug-{stage}-{name}'
    native_proof = ROOT / 'hug-proofs' / (name + '.json')
    code = [PROGRAM, ACTOR, PROGRAM.with_name('anchor_explore.py'), PROGRAM.with_name('readout.py'),
            TASK / 'src/edge_evening/hug.py', TASK / 'src/edge_hugsim/run.py', TASK / 'src/edge_hugsim/actor.py']
    cmd = [sys.executable, '-B', str(TASK / 'src/edge_cluster/submit.py'), task, '--job', NODE, '--group', GROUP,
           '--gpus', '16', '--cpus', '80', '--mem-gb', '345', '--priority', '-16']
    for p in code:
        cmd.extend(['--code', str(p.relative_to(TASK))])
    gates = [ADMISSION, ROSTER, native_proof, ROOT / 'hug-engineering.json']
    if stage == 'full':
        gates.append(SELECTION)
    for p in gates:
        cmd.extend(['--require-input', str(p.relative_to(TASK))])
    cmd.extend(['--', '{python}', '-Bu', str(PROGRAM.relative_to(TASK)), 'launch', '--stage', stage, '--name', name])
    subprocess.run(cmd, check=True, cwd=TASK, stdout=subprocess.DEVNULL)
    print(task, flush=True)


def enroll():
    admitted = read(ADMISSION)
    if not admitted['choices']:
        return
    engineer = read(ROOT / 'hug-engineering.json')
    test_name = engineer['engineering_strategy']
    if (test_name not in admitted['choices']
            or digest(RUNTIME / ('anchor-' + test_name) / 'smoke/complete.json') != engineer['native_receipt']):
        raise ValueError('Require an actual single-card corrected-heading anchor engineering episode')
    for name in admitted['choices']:
        submit(name, 'gate')


def choose():
    names = read(ADMISSION)['choices']
    panel = roster()
    raw = {}
    controls = (PRIMARY, 'expert', 'target-joint-a50')
    for arm in [*('anchor-' + n for n in names), *controls]:
        phase = 'full' if arm in controls else 'gate'
        stage = RUNTIME / arm / phase
        file = stage / 'complete.json'
        if read(file)['scenes'] != (436 if phase == 'full' else 32):
            raise ValueError('Unexpected completed panel or comparator')
        values = {}
        for row in panel:
            token = row['scenario_id']
            key, native = episode(stage / 'episodes' / arm / token / 'accepted.json')
            if key != token or native['controller'] != CONTROLLER:
                raise ValueError('Wrong real HUGSIM case')
            values[key] = native
        raw[arm] = {'native_receipt': digest(file), 'values': values}
    sourcewise = defaultdict(lambda: defaultdict(list))
    for row in panel:
        key = row['scenario_id']
        initial = {tuple(d['values'][key][f] for f in ('first', 'scenario', 'seed', 'reconstruction')) for d in raw.values()}
        if len(initial) != 1:
            raise ValueError('Initial observations differ between two real panel policies')
        for arm, values in raw.items():
            sourcewise[row['dataset']][arm].append(values['values'][key]['metrics']['hdscore'])
    scores = {arm: float(np.mean([v['metrics']['hdscore'] for v in d['values'].values()])) for arm, d in raw.items()}
    candidate = max(names, key=lambda n: scores['anchor-' + n])
    best = candidate if scores['anchor-' + candidate] > scores[PRIMARY] else None
    unchanged(SELECTION, {'admission': digest(ADMISSION), 'panel': digest(ROSTER), 'mean_scores': scores,
                         'per_source': {k: {arm: float(np.mean(v)) for arm, v in vals.items()} for k, vals in sourcewise.items()},
                         'receipts': {a: d['native_receipt'] for a, d in raw.items()}, 'full_nomination': best})
    if best is not None:
        submit(best, 'full')
    print(best, scores, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('roster', 'nominate', 'validate', 'launch', 'worker', 'enroll', 'choose'))
    parser.add_argument('--name')
    parser.add_argument('--stage', choices=('smoke', 'gate', 'full'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--rank', type=int)
    parser.add_argument('--world', type=int)
    a = parser.parse_args()
    if a.action == 'worker':
        native = hug.simulator_run
        with patch.object(native, 'case_rows', hug.cases), patch.object(native, 'verify_trace', hug.verify):
            native.worker(a.out, a.rank, a.world)
    elif a.action == 'launch':
        launch(a.name, a.stage)
    elif a.action == 'validate':
        proof(a.name)
    else:
        {'roster': roster, 'nominate': nominate, 'enroll': enroll, 'choose': choose}[a.action]()
