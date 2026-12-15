"""Bind the matched continuation weights to real NAVTEST trajectories and native scores."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from anchor_explore import ROOT as ANCHOR, package, validated_score
from bc_expand import AMEND, BC, PORTIONS, ROOT, TASK, array, bind, digest, read, unchanged
from hug_panel import HOME
from readout import apply
from recording_selection import per_scene


NAMES = {f'bc-{group.lower()}-{mode}': (group, mode) for group in PORTIONS for mode in ('pure', 'joint-a33')}
BASE = 'bc-mean-joint-a33'
PACKAGE = TASK / 'delivery/edge-g2-94-92'


def create():
    from physical_eval import assets

    torch.set_num_threads(1)
    fit = read(ROOT / 'trained/complete.json')
    if set(fit['arms']) != {f'{arm}/{seed}' for arm in PORTIONS for seed in BC}:
        raise ValueError('The one-factor continuation control grid is incomplete')
    tokens, poses, _, scores, _ = assets('TEST')
    old_tokens = array('TEST', 'token').astype(str).tolist()
    positions = {k: i for i, k in enumerate(old_tokens)}
    order = np.asarray([positions[k] for k in tokens], dtype=int)
    if len(set(tokens)) != 12146 or poses.shape != (len(tokens), 65, 8, 3):
        raise ValueError('The continuation must use the originally frozen 64 physical candidates')
    policy_files = {'base-predict': bind(PACKAGE / 'predict.py'), 'base-policy': bind(PACKAGE / 'policy.json'),
                    'core': bind(PACKAGE / 'edge_g2_core.py'), 'readout': bind(Path(__file__).with_name('readout.py'))}
    core = package().core
    exported = {}
    for group in PORTIONS:
        trajectories, models = [], []
        for seed in BC:
            leaf = ROOT / 'trained' / group / str(seed)
            archive = leaf / 'NAVTEST.npy'
            complete = leaf / 'NAVTEST.json'
            trained = leaf / 'weights.pt'
            report = read(complete)
            selected = fit['arms'][f'{group}/{seed}']
            if (selected['NAVTEST'] != bind(complete) or report['predictions'] != digest(archive)
                    or selected['train'] != bind(leaf / 'complete.json') or report['weights'] != digest(trained)
                    or report['rows'] != 12146):
                raise ValueError('Changed causal native forecast for an exactly matched seed')
            trajectories.append(torch.from_numpy(np.load(archive, allow_pickle=False)[order]))
            models.append(bind(trained))
        direct = core.decode(core.encode(torch.stack(trajectories, dim=1)).mean(1)).numpy()
        current = np.concatenate((poses[:, :64], direct[:, None]), axis=1)
        for name, (part, mode) in NAMES.items():
            if part != group:
                continue
            chosen = direct if mode == 'pure' else apply(current, scores, AMEND)
            if chosen.shape != (12146, 8, 3) or not np.isfinite(chosen).all():
                raise ValueError('A physical readout did not emit all official benchmark actions')
            prediction = ROOT / 'NAVTEST' / (name + '.json')
            unchanged(prediction, dict(zip(tokens.tolist(), chosen.tolist(), strict=True)))
            policy = HOME / name / 'policy.json'
            manifest = {'rule': {**AMEND, 'alpha': 1. if mode == 'pure' else AMEND['alpha']},
                        'programs': policy_files, 'reference_weights': models, 'mode': mode}
            unchanged(policy, manifest)
            actor = Path(__file__).with_name('anchor_control_actor.py' if mode == 'pure' else 'anchor_actor.py')
            entry = {'kind': 'custom', 'method': name, 'weights': str(policy), 'weights_sha256': digest(policy),
                     'plugin': str(actor), 'plugin_sha256': digest(actor)}
            unchanged(policy.parent / 'hug-entry.json', entry)
            exported[name] = {'NAVTEST': bind(prediction), 'policy': bind(policy), 'actor': bind(actor),
                              'trained': digest(ROOT / 'trained/complete.json')}
    unchanged(ROOT / 'NAVTEST/forecasts.json', {'rows': len(tokens), 'strategies': exported, 'protocol': AMEND})


def nav(proto):
    artifacts = read(ROOT / 'NAVTEST/forecasts.json')
    home = ROOT / 'NAVTEST'
    proofs = artifacts['strategies']
    files = {k: home / (k + '.json') for k in NAMES}
    if not all(bind(p) == proofs[k]['NAVTEST'] for k, p in files.items()):
        raise ValueError('The already generated single mixed and pure commands changed')
    native = home / proto
    if not native.exists():
        with TemporaryDirectory(dir=home) as folder:
            scratch = Path(folder) / proto
            argv = [sys.executable, '-Bu', 'src/score_policies.py', '--protocol', proto, '--split', 'TEST',
                    '--workers', '10', '--verify-scenes', '16', '--output', str(scratch)]
            for k, x in files.items():
                argv.extend(['--predictions', f'{k}={x}'])
            subprocess.run(argv, cwd=TASK, check=True, env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                           'OPENBLAS_NUM_THREADS': '1'})
            scratch.rename(native)
    complete = native / 'complete.json'
    values = {k: validated_score(complete, k, proofs[k]['NAVTEST']['sha256'], proto) for k in NAMES}
    prior_dir = ANCHOR / 'NAVTEST'
    prior = read(prior_dir / f'{proto}-ledger.json')['strategies']
    group = read(prior_dir / 'v2/complete.json')
    p = per_scene(prior_dir / 'v2', group, BASE)
    recordings, indices, counts = np.unique(p.log_name.str.rsplit('_', n=2).str[0], return_inverse=True, return_counts=True)
    if len(recordings) != 44:
        raise ValueError('Held native forecast groups changed')
    draws = np.random.default_rng(271559).multinomial(len(recordings), np.full(len(recordings), 1 / len(recordings)), size=10000)
    previous = {'bc-open-initial-pure': 'bc-mean-pure', 'bc-open-initial-joint-a33': BASE}
    bound = {k: (native, k) for k in NAMES}
    bound.update({k: (prior_dir / proto, v) for k,v in previous.items()})
    xs = {}
    for k, (directory, actor) in bound.items():
        document = read(directory / 'complete.json')
        frame = per_scene(directory, document, actor)
        if not frame.index.equals(p.index):
            raise ValueError('Matched causal scenes do not align')
        xs[k] = 100 * frame.score.to_numpy()
    result = {}
    for mode in ('pure', 'joint-a33'):
        a = 'bc-expanded-' + mode
        for b in ('bc-replay-a-' + mode, 'bc-open-initial-' + mode):
            diff = xs[a] - xs[b]
            boot = (draws @ np.bincount(indices, weights=diff)) / (draws @ counts)
            result[f'{a} minus {b}'] = {'difference': float(diff.mean()), 'ci95': np.quantile(boot, [.025,.975]).tolist()}
    threshold = 94. if proto == 'v1' else 92.
    known = {k: {**row, 'eligible': row['value'] >= threshold, 'identity': proofs[k]} for k, row in values.items()}
    unchanged(home / f'{proto}-ledger.json', {'forecast_registration': bind(home / 'forecasts.json'), 'protocol': proto,
              'new': known, 'original': {k: prior[v] for k, v in previous.items()}, 'contrasts': result,
              'recordings': len(recordings), 'scenes': len(p), 'threshold': threshold})
    print(proto, {k: (s['value'],s['eligible']) for k,s in known.items()}, result, flush=True)


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('phase', choices=('forecasts', 'v1', 'v2'))
    phase = arg.parse_args().phase
    if phase == 'forecasts':
        create()
    else:
        nav(phase)
