"""Prepare the same native 32-case HUGSIM panel for the eligible source-recovery reference."""

import argparse
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import anchor_hug
from anchor_explore import PACKAGE
from hug_panel import HOME
from hug_panel_replication import paired
from hug_readout import module
from hug_search import CONTROLLER, NODE, PRIMARY, RUNTIME, episode
from recovery_anchor import ROOT, TASK, RULES, digest, read, unchanged


NAME = 'recorded-recovery-mean-a20'
ARM = 'anchor-' + NAME
SOURCE = HOME / 'recovery-demonstration' / 'hug-entry.json'
ACTOR = Path(__file__).with_name('recovery_anchor_actor.py')


def artifact(path, expected=None):
    checksum = digest(path)
    if expected is not None and checksum != expected:
        raise ValueError('Recovery or proposal dependency changed after native scoring')
    return {'path': str(path.relative_to(TASK)), 'sha256': checksum}


def model(name):
    if name != NAME:
        raise ValueError('Only the highest fixed source-recovery B is enabled for a HUG panel')
    ref = read(SOURCE)
    policy = HOME / ARM / 'policy.json'
    config = {'rule': RULES[name], 'generator': artifact(PACKAGE / 'predict.py'),
              'readout': artifact(Path(__file__).with_name('readout.py')),
              'reference': {'program': artifact(Path(ref['plugin']), ref['plugin_sha256']),
                            'weights': artifact(Path(ref['weights']), ref['weights_sha256'])}}
    unchanged(policy, config)
    unchanged(policy.parent / 'hug-entry.json', {'kind': 'custom', 'method': ARM, 'weights': str(policy),
              'weights_sha256': digest(policy), 'plugin': str(ACTOR), 'plugin_sha256': digest(ACTOR)})
    return ARM, policy


def verify():
    import torch

    _, policy = model(NAME)
    native_root = ROOT / 'NAVTEST'
    forecast = native_root / (NAME + '.json')
    ledger = read(native_root / 'v2-ledger.json')['strategies'][NAME]
    if not ledger['eligible'] or ledger['forecast_sha256'] != digest(forecast):
        raise ValueError('The native v2 recovery-reference policy changed')
    torch.set_num_threads(1)
    sample = PACKAGE / 'example-features.npz'
    with np.load(sample, allow_pickle=False) as fixture:
        tokens = fixture['tokens'].tolist()
        inputs = [torch.from_numpy(fixture[k]) for k in ('z', 'query', 'aux')]
    output = module('edge_causal_recovery_panel', ACTOR).load_policy(policy)(*inputs).numpy()
    ref = read(forecast)
    wanted = np.asarray([ref[key] for key in tokens], dtype=np.float32)
    delta = float(np.max(np.abs(output - wanted)))
    if output.shape != (len(tokens), 8, 3) or delta > 1.e-4:
        raise ValueError(f'Live recovery HUG actor failed precise original observation parity: {delta}')
    report = {'actor': digest(ACTOR), 'checkpoint': digest(policy), 'n': len(tokens), 'max_error': delta,
              'forecast': digest(forecast), 'source_nav': ledger}
    unchanged(anchor_hug.ROOT / 'hug-proofs' / (NAME + '.json'), report)
    print(NAME, report, flush=True)


def allowed():
    bc = read(anchor_hug.ROOT / 'hug-full-accepted.json')
    if bc['full']['scenes'] != 436 or bc['full']['hd'] >= .45:
        raise ValueError('The recovery HUGSIM panel is only admitted after a full, sub-threshold BC result')
    return bc


def launch(stage):
    allowed()
    with patch.object(anchor_hug, 'model', model), patch.object(anchor_hug, 'ACTOR', ACTOR):
        anchor_hug.launch(NAME, stage)


def submit():
    allowed()
    job = 'c4-e4-recovery-anchor-hug-gate'
    args = [sys.executable, '-B', 'src/edge_cluster/submit.py', job, '--job', NODE, '--group', 'c4-vla1202-recovery-anchor-hug',
            '--gpus', '16', '--cpus', '80', '--mem-gb', '345', '--priority', '-14']
    for source in ('recovery_anchor_hug.py', 'recovery_anchor_actor.py', 'anchor_hug.py', 'readout.py', 'recovery_anchor.py'):
        args.extend(['--code', 'src/edge_target_explore/' + source])
    for gate in (anchor_hug.ROOT / 'hug-full-accepted.json', RUNTIME / ARM / 'smoke/complete.json', anchor_hug.ROSTER):
        args.extend(['--require-input', str(gate.relative_to(TASK))])
    args.extend(['--', '{python}', '-Bu', 'src/edge_target_explore/recovery_anchor_hug.py', 'gate'])
    subprocess.run(args, check=True, cwd=TASK, stdout=subprocess.DEVNULL)
    print(job, flush=True)


def compare():
    tokens = [row['scenario_id'] for row in anchor_hug.roster()]
    scores, paths, rows = {}, {}, {}
    for actor, stage in ((ARM, 'gate'), ('anchor-bc-mean-joint-a33', 'gate'), (PRIMARY, 'full'), ('target-v2-e80-a50', 'full')):
        parent = RUNTIME / actor / stage
        proof = parent / 'complete.json'
        if (read(proof)['scenes'], read(proof)['controller']) != (32 if stage == 'gate' else 436, CONTROLLER):
            raise ValueError('Not the same real episode panel population')
        paths[actor] = digest(proof)
        results = dict(episode(parent / 'episodes' / actor / k / 'accepted.json') for k in tokens)
        if set(results) != set(tokens):
            raise ValueError('Wrong accepted native roster')
        rows[actor] = results
        scores[actor] = float(np.mean([v['metrics']['hdscore'] for v in results.values()]))
    effects = {actor: paired(rows, ARM, actor, tokens) for actor in rows if actor != ARM}
    unchanged(ROOT / 'HUGSIM/panel.json', {'cases': len(tokens), 'hd': scores, 'pair': effects, 'native': paths,
              'scope': '32-case follow-up after the BC full result. No full score.'})
    print(scores, effects, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('validate', 'smoke', 'gate', 'submit', 'compare'))
    action = p.parse_args().action
    if action in ('smoke', 'gate'):
        launch(action)
    else:
        {'validate': verify, 'submit': submit, 'compare': compare}[action]()
