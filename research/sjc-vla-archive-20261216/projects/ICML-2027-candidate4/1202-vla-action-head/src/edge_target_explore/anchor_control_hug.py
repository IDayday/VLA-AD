"""Run and pair the actual three-BC pure reference under the corrected heading controller."""

import argparse
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import anchor_hug
from anchor_explore import PACKAGE, ROOT, TASK, digest, read, unchanged, validated_score
from hug_panel import HOME
from hug_panel_replication import paired
from hug_readout import module
from hug_search import CONTROLLER, NODE, PRIMARY, RUNTIME, episode


CHOICE = 'bc-mean-joint-a33'
MODES = {'bc-mean-pure-control': 'pure', 'bc-mean-hard-control': 'hard'}
ACTOR = Path(__file__).with_name('anchor_control_actor.py')
DOC = TASK / 'research/edge-bc-anchor-direct-control.md'
OUT = ROOT / 'direct-control'
AUTHORITY = OUT / 'full-admission.json'


def model(name):
    old_policy = HOME / ('anchor-' + CHOICE) / 'policy.json'
    if digest(old_policy) != read(ROOT / 'hug-proofs' / (CHOICE + '.json'))['checkpoint']:
        raise ValueError('The already tested BC reference checkpoint changed')
    base = read(old_policy)
    kind = MODES[name]
    arm = 'anchor-' + name
    path = HOME / arm / 'policy.json'
    changed = {**base['rule'], 'alpha': 1. if kind == 'pure' else 0.}
    unchanged(path, {**base, 'rule': changed, 'mode': kind})
    entry = {'kind': 'custom', 'method': arm, 'weights': str(path), 'weights_sha256': digest(path),
             'plugin': str(ACTOR), 'plugin_sha256': digest(ACTOR)}
    unchanged(path.parent / 'hug-entry.json', entry)
    return arm, path


def proof(name):
    import torch

    torch.set_num_threads(1)
    arm, policy = model(name)
    fixture = PACKAGE / 'example-features.npz'
    with np.load(fixture, allow_pickle=False) as archive:
        tokens = archive['tokens'].tolist()
        inputs = [torch.from_numpy(archive[k]) for k in ('z', 'query', 'aux')]
    actual = module('edge_fixed_anchor_control', ACTOR).load_policy(policy)(*inputs).numpy()
    if actual.shape != (len(tokens), 8, 3) or not np.isfinite(actual).all():
        raise ValueError('The same observation did not produce a legal real model forecast')
    verification = {'samples': len(tokens), 'fixture': digest(fixture), 'scientific_plan': digest(DOC)}
    if MODES[name] == 'pure':
        nav = ROOT / 'NAVTEST'
        path = nav / 'bc-mean-pure.json'
        score = read(path)
        expected = np.array([score[k] for k in tokens], dtype=np.float32)
        diff = float(np.max(np.abs(expected - actual)))
        if diff > 1.e-5:
            raise ValueError('The pure executed BC mean changed from the complete NAVTEST physical control')
        verification.update(delta=diff, NAVTEST={v: validated_score(nav / v / 'complete.json', 'bc-mean-pure', digest(path), v)
                                                 for v in ('v1', 'v2')})
    unchanged(ROOT / 'hug-proofs' / (name + '.json'), {'checkpoint': digest(policy), 'actor': digest(ACTOR), **verification})
    print(arm, verification, flush=True)


def launch(name, stage):
    if MODES[name] == 'hard' and stage != 'smoke':
        raise ValueError('The hard BC comparison is limited to the short physical diagnostic')
    with (patch.object(anchor_hug, 'model', model), patch.object(anchor_hug, 'ACTOR', ACTOR),
          patch.object(anchor_hug, 'SELECTION', AUTHORITY)):
        anchor_hug.launch(name, stage)


def submit(name, stage):
    job = f'c4-e4-anchor-control-{stage}-{name}'
    control_file = RUNTIME / ('anchor-' + name) / 'smoke/complete.json'
    keys = [ROOT / 'hug-proofs' / (name + '.json'), anchor_hug.ROSTER, control_file, DOC]
    if stage == 'full':
        keys.append(AUTHORITY)
    args = [sys.executable, '-B', 'src/edge_cluster/submit.py', job, '--job', NODE, '--group', 'c4-vla1202-anchor-control',
            '--gpus', '16', '--cpus', '80', '--mem-gb', '345', '--priority', '-15']
    for f in ('anchor_control_hug.py', 'anchor_control_actor.py', 'anchor_actor.py', 'anchor_hug.py', 'readout.py'):
        args.extend(['--code', 'src/edge_target_explore/' + f])
    for p in keys:
        args.extend(['--require-input', str(p.relative_to(TASK))])
    args.extend(['--', '{python}', '-Bu', 'src/edge_target_explore/anchor_control_hug.py', 'launch', name, stage])
    subprocess.run(args, cwd=TASK, check=True, stdout=subprocess.DEVNULL)
    print(job, flush=True)


def check(name):
    arm = 'anchor-' + name
    candidate = 'anchor-' + CHOICE
    means = {}
    episodes = {}
    tokens = [row['scenario_id'] for row in anchor_hug.roster()]
    for head, phase in ((arm, 'gate'), (candidate, 'gate'), (PRIMARY, 'full')):
        root = RUNTIME / head / phase
        info = read(root / 'complete.json')
        if (info['controller'], info['scenes']) != (CONTROLLER, 32 if phase == 'gate' else 436):
            raise ValueError('Physical control panel is incomplete')
        rows = {}
        for k in tokens:
            label, state = episode(root / 'episodes' / head / k / 'accepted.json')
            if k != label:
                raise ValueError('Control panel observation mismatch')
            rows[k] = state
        means[head] = {'hd': float(np.mean([x['metrics']['hdscore'] for x in rows.values()])),
                       'official': digest(root / 'complete.json')}
        episodes[head] = rows
    delta = paired(episodes, candidate, arm, tokens)
    old = paired(episodes, arm, PRIMARY, tokens)
    unchanged(OUT / 'panel.json', {'scores': means, 'panels': len(tokens), 'candidate_minus_direct': delta,
                                  'direct_minus_original': old, 'in_explanatory_range': delta['difference'] <= .03})
    print(means, delta, flush=True)


def consider(name):
    control = read(OUT / 'panel.json')
    h = read(ROOT / 'hug-full-accepted.json')
    if h['strategy'] != CHOICE or h['full']['scenes'] != 436:
        raise ValueError('Replacement reference full candidate not yet accepted')
    candidate_passed = h['full']['hd'] >= .45
    if candidate_passed or control['in_explanatory_range']:
        unchanged(AUTHORITY, {'full_nomination': name, 'main_full': digest(ROOT / 'hug-full-accepted.json'),
                              'panel': digest(OUT / 'panel.json'), 'main_attained': candidate_passed})
        submit(name, 'full')
    else:
        unchanged(AUTHORITY, {'full_nomination': None, 'main_full': digest(ROOT / 'hug-full-accepted.json'),
                              'panel': digest(OUT / 'panel.json'), 'main_attained': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('validate', 'launch', 'submit', 'check', 'consider'))
    p.add_argument('name', choices=MODES)
    p.add_argument('stage', nargs='?', choices=('smoke', 'gate', 'full'))
    a = p.parse_args()
    if a.action in ('launch', 'submit'):
        {'launch': launch, 'submit': submit}[a.action](a.name, a.stage)
    else:
        {'validate': proof, 'check': check, 'consider': consider}[a.action](a.name)
