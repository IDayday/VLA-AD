"""Replay the same fixed source-support switch on full NAVTEST and existing Waymo features."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from anchor_explore import ROOT as ANCHOR, TASK, digest, read, unchanged, validated_score
from recording_selection import per_scene


NAME = 'bc-mean-source-guard'
ROOT = TASK / 'runtime/edge-target-explore/bc-source-guard'
SUPPORT = TASK / 'runtime/edge-evening'
WAYMO = TASK / 'runtime/edge-waymo'
ACTOR = Path(__file__).with_name('bc_guard_actor.py')
POLICY = ROOT / 'policy.json'
FORMAL = (ANCHOR / 'NAVTEST').resolve()
CHOICE, PURE = 'bc-mean-joint-a33', 'bc-mean-pure'
DOCUMENT = TASK / 'research/edge-bc-source-guard.md'


def bind(path):
    return {'path': str(path.relative_to(TASK)), 'sha256': digest(path)}


def freeze():
    state = SUPPORT / 'support.json'
    info = read(state)
    fit = SUPPORT / 'menu/fit/complete.json'
    original = TASK / 'runtime/edge-proposal-transfer/full/trained/sft-g2/winner-271011/weights.pt'
    scored = read(SUPPORT / 'menu/TEST/complete.json')
    if (info['groups'], info['rows'], info['sha256'], info['source'], scored['weights']['gen-271011']) != (
            85, 12288, digest(SUPPORT / 'source-support.pt'), digest(fit), digest(original)):
        raise ValueError('The original source support contract changed')
    mixture = TASK / 'runtime/edge-evening/policies' / ('anchor-' + CHOICE) / 'policy.json'
    original_mixture = read(ANCHOR / 'hug-proofs' / (CHOICE + '.json'))
    if digest(mixture) != original_mixture['checkpoint']:
        raise ValueError('The qualified BC mixture weight identity changed')
    pay = {'source_support_weights': bind(SUPPORT / 'source-support.pt'),
           'source_support_logic': bind(TASK / 'src/edge_evening/selection.py'), 'source_generator': bind(original),
           'mixture_program': bind(Path(__file__).with_name('anchor_actor.py')), 'mixture_policy': bind(mixture),
           'threshold': info['value']}
    unchanged(POLICY, pay)
    path = ROOT / 'freeze.json'
    signature = {'policy': bind(POLICY), 'fit': bind(fit), 'calibration': bind(state), 'experiment': bind(DOCUMENT),
                 'actor': bind(ACTOR), 'program': bind(Path(__file__)), 'NAVTEST_cache': bind(SUPPORT / 'menu/TEST/complete.json'),
                 'route': {'in_support': CHOICE, 'outside_support': PURE}}
    if not path.is_file():
        unchanged(path, {'utc': datetime.now(timezone.utc).isoformat(), **signature})
    if {k: v for k, v in read(path).items() if k != 'utc'} != signature:
        raise ValueError('Changed fixed source guard after registration')
    return pay


def export_nav():
    import torch
    from bc_guard_actor import Support

    cfg = freeze()
    torch.set_num_threads(1)
    home = SUPPORT / 'menu/TEST'
    context, command = home / 'context.npy', home / 'commands.npz'
    receipt = read(home / 'complete.json')
    if digest(context) != receipt['context_sha256'] or digest(command) != receipt['commands_sha256']:
        raise ValueError('Changed 216-channel prefix of the cached causal context')
    with np.load(command, allow_pickle=False) as z:
        tokens = z['tokens'].astype(str).tolist()
    ctx = np.load(context, allow_pickle=False)
    if ctx.shape != (12146, 441) or len(set(tokens)) != 12146:
        raise ValueError('Incomplete NAVTEST context')
    guard = Support(cfg)
    distances = torch.cat([guard.distances(torch.from_numpy(ctx[i:i+128])) for i in range(0, len(ctx), 128)]).numpy()
    old = read(SUPPORT / 'official/TEST/exports.json')
    if old['source_support_outliers'] != int((distances > cfg['threshold']).sum()):
        raise ValueError('Independent NAVTEST calculation differs from the existing exact source support rule')
    plans = branches(FORMAL, tokens)
    out, routing = chosen(tokens, distances, plans, cfg['threshold'])
    target = ROOT / 'NAVTEST/guard.json'
    unchanged(target, out)
    unchanged(ROOT / 'NAVTEST/routing.json', {'route': routing, 'forecasts': bind(target), 'reference': plans['identities'],
                                             'threshold': cfg['threshold'], 'old_outside': old['source_support_outliers']})


def branches(folder, keys):
    ids, arms = {}, {}
    accepted = read(folder / 'exports.json')
    for role, arm in ((CHOICE, CHOICE), (PURE, PURE)):
        path = folder / (arm + '.json')
        raw = read(path)
        if set(raw) != set(keys) or digest(path) != accepted['outputs'][arm]:
            raise ValueError('The already accepted physical trajectories changed')
        ids[role] = bind(path)
        arms[role] = raw
    return {'arms': arms, 'identities': ids}


def chosen(tokens, distances, plans, threshold):
    if len(tokens) != len(distances) or not np.isfinite(distances).all():
        raise ValueError('A causal support decision is missing')
    selected, rows = {}, {}
    for frame, d in zip(tokens, distances, strict=True):
        branch = PURE if d > threshold else CHOICE
        selected[frame] = plans['arms'][branch][frame]
        rows[frame] = {'distance': float(d), 'executed': branch}
    return selected, rows


def nav(protocol):
    freeze()
    home = ROOT / 'NAVTEST'
    routing = read(home / 'routing.json')
    plan = home / 'guard.json'
    if routing['forecasts'] != bind(plan):
        raise ValueError('Changed frozen guard prediction')
    parent = home / protocol
    if not (parent / 'complete.json').is_file():
        with TemporaryDirectory(dir=home) as hold:
            scratch = Path(hold) / protocol
            argv = [sys.executable, '-Bu', 'src/score_policies.py', '--protocol', protocol, '--split', 'TEST',
                    '--workers', '10', '--verify-scenes', '16', '--predictions', f'{NAME}={plan}', '--output', str(scratch)]
            subprocess.run(argv, cwd=TASK, env={**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                           'MKL_NUM_THREADS': '1'}, check=True)
            scratch.rename(parent)
    receipt = parent / 'complete.json'
    model = validated_score(receipt, NAME, digest(plan), protocol)
    public = per_scene(parent, read(receipt), NAME)
    logs_root = FORMAL / 'v2'
    logs = per_scene(logs_root, read(logs_root / 'complete.json'), CHOICE)
    if not logs.index.equals(public.index):
        raise ValueError('Expected the same target tokens and original recordings')
    ids, indices, counts = np.unique(logs.log_name.str.rsplit('_', n=2).str[0], return_inverse=True, return_counts=True)
    if len(ids) != 44:
        raise ValueError('Expected 44 matched recording groups')
    draws = np.random.default_rng(271477).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=10000)
    effects = {}
    for arm in (CHOICE, PURE):
        control = FORMAL / protocol
        frame = per_scene(control, read(control / 'complete.json'), arm)
        if not frame.index.equals(logs.index):
            raise ValueError('Expected matched original references')
        delta = 100 * (public.score.to_numpy() - frame.score.to_numpy())
        ci = np.quantile((draws @ np.bincount(indices, weights=delta)) / (draws @ counts), [.025, .975])
        effects[arm] = {'difference': float(delta.mean()), 'ci95': ci.tolist()}
    out = sum(v['executed'] == PURE for v in routing['route'].values())
    report = {**model, 'protocol': protocol, 'outside_support': out, 'scenes': 12146, 'controls': effects,
              'eligible': model['value'] >= (94. if protocol == 'v1' else 92.), 'policy': bind(POLICY)}
    unchanged(home / f'{protocol}-ledger.json', report)
    print(protocol, report, flush=True)


def export_wod():
    import torch
    from bc_guard_actor import Support

    cfg = freeze()
    torch.set_num_threads(1)
    sys.path.insert(0, str(TASK / 'src/edge_waymo'))
    from common import bind as waymo_bind, once
    features = WAYMO / 'extensions/dlc/features-complete.json'
    current = read(features)
    if current['status'] != 'FEATURE_REPLAY_BITWISE_ACCEPTED' or current['cards'] != 16 or len(current['frames']) != 479:
        raise ValueError('Waymo feature identity differs from scored BC policies')
    tokens = sorted(current['frames'])
    heads = WAYMO / 'extensions/heads'
    originals = {CHOICE: heads / ('anchor-' + CHOICE) / 'dlc', PURE: heads / 'anchor-bc-mean-pure-control/dlc'}
    arms, proof = {}, {}
    for name, folder in originals.items():
        ref = folder / 'predicted.json'
        data, accepted = read(ref), read(folder / 'accepted.json')
        if (accepted['predictions'] != waymo_bind(ref) or data['paired_feature_manifest'] != waymo_bind(features)
                or set(data['trajectories']) != set(tokens)):
            raise ValueError('The actual matched WOD physical reference changed')
        arms[name] = data['trajectories']
        proof[name] = bind(ref)
    q, u = [], []
    for key in tokens:
        row = current['frames'][key]['feature']
        path = Path(row['path'])
        if digest(path) != row['sha256']:
            raise ValueError('Changed scored Waymo inputs')
        with np.load(path, allow_pickle=False) as observed:
            q.append(observed['query'])
            u.append(observed['aux'])
    distance = Support(cfg).from_features(torch.from_numpy(np.stack(q)), torch.from_numpy(np.stack(u))).numpy()
    selected, routing = chosen(tokens, distance, {'arms': arms}, cfg['threshold'])
    out = heads / NAME
    once(out / 'dlc/predicted.json', {'arm': NAME, 'freeze': waymo_bind(out / 'freeze.json'),
         'paired_feature_manifest': waymo_bind(features), 'trajectories': selected})
    unchanged(ROOT / 'WOD/routing.json', {'policies': proof, 'threshold': cfg['threshold'], 'routes': routing,
                                         'feature': bind(features), 'forecast': bind(out / 'dlc/predicted.json')})
    print('Waymo outside source', sum(k['executed'] == PURE for k in routing.values()), 'of', len(routing), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('freeze', 'nav-export', 'v1', 'v2', 'wod-export'))
    args = p.parse_args()
    if args.action in ('v1', 'v2'):
        nav(args.action)
    else:
        {'freeze': freeze, 'nav-export': export_nav, 'wod-export': export_wod}[args.action]()
