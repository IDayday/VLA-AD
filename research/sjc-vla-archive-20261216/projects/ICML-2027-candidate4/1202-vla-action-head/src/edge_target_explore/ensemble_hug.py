"""Carry the single qualified six-proposal ensemble into the same native HUGSIM panel."""

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import anchor_hug
from anchor_explore import PACKAGE, TASK
from hug_panel import CONTROLLER, HOME
from hug_panel_replication import paired
from hug_readout import module
from hug_search import NODE, RUNTIME, digest, episode, read, unchanged


NAME = 'proposal-ensemble-se2-mean'
GROUP = 'c4-vla1202-ensemble-hug'
BASE = TASK / 'runtime/edge-external/proposal-ensemble'
ENTRY = BASE / 'policies' / NAME / 'hug-entry.json'
REAL = ENTRY.with_name('same-actor-proof.json')
ACTOR = TASK / 'src/edge_external/proposal_ensemble_actor.py'
ROOT = TASK / 'runtime/edge-target-explore/ensemble-hug'
PLAN = TASK / 'research/edge-six-proposal-hug-panel.md'
SELECT = ROOT / 'panel.json'
CONTROLS = {'anchor-bc-mean-joint-a33': 'gate', 'anchor-bc-mean-pure-control': 'gate', 'expert': 'full'}


def model(name):
    if name != NAME:
        raise ValueError('Only the indicated B qualified for this actual ensemble probe')
    locked = read(REAL)
    entry = read(ENTRY)
    realtime = locked['realtime']
    if (locked['scenes'] != 12146 or locked['role'] != 'B' or locked['v2_native']['absolute'] < 92
            or locked['exact_hug_entry']['sha256'] != digest(ENTRY) or entry['plugin_sha256'] != digest(ACTOR)
            or entry['weights_sha256'] != locked['weights_sha256'] or digest(Path(entry['weights'])) != locked['weights_sha256']
            or digest(Path(realtime['path'])) != realtime['sha256']):
        raise ValueError('The same-actor real bridge or qualified native B identity changed')
    path = HOME / NAME / 'hug-entry.json'
    unchanged(path, entry)
    return NAME, Path(entry['weights'])


def verified():
    import torch

    _, policy = model(NAME)
    original = read(REAL)
    forecasts = Path(original['prediction_file'])
    if digest(forecasts) != original['prediction_sha256']:
        raise ValueError('The exact offline candidate changes underlying native NAVTEST identity')
    for proto in ('v1', 'v2'):
        source = forecasts.parent / f'native-{proto}/complete.json'
        x = read(source)
        if (digest(source) != original['native_receipts'][proto] or not x['full_split_covered'] or x['scenes'] != 12146
                or x['predictions'][NAME]['sha256'] != digest(forecasts)):
            raise ValueError('Missing matched complete NAVTEST native receipt')
    torch.set_num_threads(1)
    fixture = PACKAGE / 'example-features.npz'
    with np.load(fixture, allow_pickle=False) as row:
        token = row['tokens'].tolist()
        data = [torch.from_numpy(row[k]) for k in ('z', 'query', 'aux')]
    p = module('live_proposal_ensemble_probe', ACTOR).load_policy(policy)(*data).numpy()
    x = read(forecasts)
    y = np.asarray([x[k] for k in token], dtype=np.float32)
    err = float(np.abs(p-y).max())
    if p.shape != (len(token), 8, 3) or err > 1.e-5:
        raise ValueError('Loaded HUG ensemble differs from the exact qualified native NAVTEST trajectories')
    unchanged(anchor_hug.ROOT / 'hug-proofs' / (NAME + '.json'), {'checkpoint': digest(policy), 'actor': digest(ACTOR),
              'n': len(token), 'fixture': digest(fixture), 'max_error': err, 'native': digest(REAL), 'rule_proof': digest(PLAN)})
    print(NAME, err, flush=True)


def launch(stage):
    with (patch.object(anchor_hug, 'model', model), patch.object(anchor_hug, 'ACTOR', ACTOR),
          patch.object(anchor_hug, 'SELECTION', SELECT)):
        anchor_hug.launch(NAME, stage)


def submit(stage):
    task = 'c4-e4-ensemble-hug-' + stage
    registered = TASK / 'records/edge-cluster/tasks' / (task + '.json')
    if registered.is_file():
        return
    cmd = [sys.executable, '-B', 'src/edge_cluster/submit.py', task, '--group', GROUP, '--job', NODE,
           '--gpus', '16', '--cpus', '80', '--mem-gb', '345', '--priority', '-15']
    for p in (Path(__file__), ACTOR, TASK / 'src/edge_target_explore/anchor_hug.py', TASK / 'src/edge_hugsim/actor.py'):
        cmd.extend(['--code', str(p.relative_to(TASK))])
    deps = [REAL, PLAN, anchor_hug.ROSTER, RUNTIME / NAME / 'smoke/complete.json']
    if stage == 'full':
        deps.append(SELECT)
    for p in deps:
        cmd.extend(['--require-input', str(p.relative_to(TASK))])
    cmd.extend(['--', '{python}', '-Bu', 'src/edge_target_explore/ensemble_hug.py', stage])
    subprocess.run(cmd, check=True, cwd=TASK, stdout=subprocess.DEVNULL)
    print(task, flush=True)


def compare():
    panel = anchor_hug.roster()
    selected = [r['scenario_id'] for r in panel]
    data, receipts = {}, {}
    for key, profile in {NAME: 'gate', **CONTROLS}.items():
        path = RUNTIME / key / profile
        complete = path / 'complete.json'
        if (read(complete)['scenes'], read(complete)['controller']) != (32 if profile == 'gate' else 436, CONTROLLER):
            raise ValueError('Incomplete corrected-heading 32 or original full control')
        data[key] = dict(episode(path / 'episodes' / key / tok / 'accepted.json') for tok in selected)
        receipts[key] = digest(complete)
    means = {k: float(np.mean([v['metrics']['hdscore'] for v in items.values()])) for k, items in data.items()}
    diffs = {k: paired(data, NAME, k, selected) for k in CONTROLS}
    domains = defaultdict(list)
    for row in panel:
        domains[row['dataset']].append(row['scenario_id'])
    stratified = {k: paired(data, NAME, next(iter(CONTROLS)), rows) for k, rows in domains.items()}
    passed = diffs[next(iter(CONTROLS))]['difference'] >= .015 and sum(x['difference'] >= 0 for x in stratified.values()) >= 2
    outcome = {'full_nomination': NAME if passed else None, 'means': means, 'matched': diffs, 'per_source': stratified,
               'HUG_native': receipts, 'scope': 'target selection on the preregistered 32, six-head compute allocation',
               'NAVTEST_WOD_identity_sha256': digest(REAL), 'study_sha256': digest(PLAN)}
    unchanged(SELECT, outcome)
    if passed:
        submit('full')
    print(means, stratified, passed, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('validate', 'smoke', 'gate', 'full', 'submit', 'compare'))
    action = p.parse_args().action
    if action in ('smoke', 'gate', 'full'):
        launch(action)
    elif action == 'submit':
        submit('gate')
    else:
        {'validate': verified, 'compare': compare}[action]()
