"""Use frozen learned recovery references within the fixed menu and fully replay NAVTEST."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from anchor_explore import ROOT as ANCHOR, OLD, TASK, digest, read, unchanged, validated_score
from readout import apply
from recording_selection import per_scene


ROOT = OLD / 'recovery-anchor-probe'
BASE = TASK / 'runtime/edge-source-recovery'
SOURCE = BASE / 'official/TEST'
PLAN = TASK / 'research/edge-recovery-anchor-probe.md'
REFERENCES = ('recorded-recovery-mean', 'repeat-clean-mean', 'live-expert-recovery-mean')
ALPHAS = {'a33': 1 / 3, 'a20': .2}
RULES = {ref + '-' + suffix: {'column': 'joint', 'epsilon': .008, 'alpha': a, 'reference': ref}
         for ref in REFERENCES for suffix, a in ALPHAS.items()}


def freeze():
    dst = ROOT / 'freeze.json'
    receipt = SOURCE / 'exports.json'
    old = read(receipt)
    if old['bound'] != digest(BASE / 'frozen-policy.json') or old['rows'] != 12146:
        raise ValueError('Unexpected original learned recovery forecasts')
    assets = {'source_receipt': digest(receipt), 'actions': {arm: old['files'][arm] for arm in REFERENCES},
              'plan': digest(PLAN), 'rules': RULES, 'program': digest(Path(__file__)),
              'common_candidates': digest(TASK / 'runtime/edge-credible-ties/cohorts/TEST/complete.json')}
    if not dst.is_file():
        unchanged(dst, {**assets, 'registered_utc': datetime.now(timezone.utc).isoformat()})
    if assets != {k: v for k, v in read(dst).items() if k != 'registered_utc'}:
        raise ValueError('The frozen recovery-anchor probe changed')
    return assets


def export():
    from physical_eval import assets

    signature = freeze()
    tokens, physical, _, q, _ = assets('TEST')
    if len(set(tokens)) != 12146 or physical.shape != (12146, 65, 8, 3) or q.shape != (12146, 64, 2):
        raise ValueError('Common real 64-candidate outputs changed')
    direct = {}
    for name, checksum in signature['actions'].items():
        p = SOURCE / (name + '.json')
        ref = read(p)
        if digest(p) != checksum or set(ref) != set(tokens):
            raise ValueError('The pure direct recovery forecast changed')
        direct[name] = np.asarray([ref[k] for k in tokens], dtype=np.float32)
    visited = {}
    for name, rule in RULES.items():
        menu = np.concatenate((physical[:, :64], direct[rule['reference']][:, None]), axis=1)
        plans = apply(menu, q, rule)
        if plans.shape != (len(tokens), 8, 3) or not np.isfinite(plans).all():
            raise ValueError('Invalid complete recovery-decode forecasts')
        target = ROOT / 'NAVTEST' / (name + '.json')
        unchanged(target, dict(zip(tokens.tolist(), plans.tolist(), strict=True)))
        visited[name] = digest(target)
    unchanged(ROOT / 'NAVTEST' / 'exports.json', {'frozen': digest(ROOT / 'freeze.json'), 'forecasts': visited})


def evaluate(version):
    signature = freeze()
    home = ROOT / 'NAVTEST'
    ex = read(home / 'exports.json')
    if ex['frozen'] != digest(ROOT / 'freeze.json'):
        raise ValueError('Invalid source recovery trial')
    paths = {name: home / (name + '.json') for name in RULES}
    if any(digest(p) != ex['forecasts'][k] for k, p in paths.items()):
        raise ValueError('Frozen scored action changed')
    output = home / version
    if not output.is_dir():
        with TemporaryDirectory(dir=home) as work:
            tmp = Path(work) / version
            command = [sys.executable, '-Bu', 'src/score_policies.py', '--protocol', version, '--split', 'TEST',
                       '--workers', '10', '--verify-scenes', '16', '--output', str(tmp)]
            for arm, p in paths.items():
                command.extend(['--predictions', f'{arm}={p}'])
            subprocess.run(command, cwd=TASK, check=True, env={**os.environ, 'OPENBLAS_NUM_THREADS': '1',
                           'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
            tmp.rename(output)
    receipt = output / 'complete.json'
    bound = {name: validated_score(receipt, name, ex['forecasts'][name], version) for name in RULES}
    source_native = SOURCE / f'native-{version}/complete.json'
    direct = {name: validated_score(source_native, name, signature['actions'][name], version) for name in REFERENCES}
    control_path = OLD / 'NAVTEST' / f'{version}-ledger.json'
    original = read(control_path)['fixed_reference']['same-epsilon-ungated']
    bc_control = read(ANCHOR / 'NAVTEST' / f'{version}-ledger.json')['strategies']['bc-mean-joint-a33']
    threshold = 94. if version == 'v1' else 92.
    result = {'protocol': version, 'forecasts': digest(home / 'exports.json'),
              'strategies': {k: {**v, 'eligible': v['value'] >= threshold, 'rule': RULES[k]} for k, v in bound.items()},
              'old_pure': direct, 'original_drivor_ungated': original, 'bc_mean_ungated': bc_control}
    unchanged(home / f'{version}-ledger.json', result)
    print(version, {k: (v['value'], v['eligible']) for k, v in result['strategies'].items()}, flush=True)


def paired():
    home = ROOT / 'NAVTEST'
    folder = home / 'v2'
    ref_frame = per_scene(folder, read(folder / 'complete.json'), next(iter(RULES)))
    ids, ix, n = np.unique(ref_frame.log_name.str.rsplit('_', n=2).str[0], return_inverse=True, return_counts=True)
    if len(ids) != 44:
        raise ValueError('Wrong original recording population')
    draws = np.random.default_rng(271457).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=10000)
    output = {}
    for v in ('v1', 'v2'):
        native = home / v
        admitted = read(home / f'{v}-ledger.json')
        baseline = TASK / 'runtime/edge-local-consensus/control-audit/official/TEST' / f'native-{v}'
        controls = {'original-drivor': (baseline, 'same-epsilon-ungated'),
                    'bc-mean': (ANCHOR / 'NAVTEST' / v, 'bc-mean-joint-a33')}
        images = {k: (native, k) for k in RULES}
        arrays = {}
        for key, (f, arm) in {**images, **controls}.items():
            frame = per_scene(f, read(f / 'complete.json'), arm)
            if not frame.index.equals(ref_frame.index):
                raise ValueError('The matched native requests changed')
            arrays[key] = 100 * frame.score.to_numpy()
        effects = {}
        for alpha in ALPHAS:
            for k in (REFERENCES[0], REFERENCES[2]):
                arm = k + '-' + alpha
                for ref in (REFERENCES[1] + '-' + alpha, *controls):
                    diff = arrays[arm] - arrays[ref]
                    boot = (draws @ np.bincount(ix, weights=diff)) / (draws @ n)
                    effects[f'{arm} minus {ref}'] = {'difference': float(diff.mean()), 'ci95': np.quantile(boot, [.025, .975]).tolist()}
        output[v] = {'ledger': digest(home / f'{v}-ledger.json'), 'paired': effects,
                     'eligible': [k for k, s in admitted['strategies'].items() if s['eligible']]}
    unchanged(home / 'paired-anchors.json', {'protocols': output, 'n': len(ref_frame), 'recordings': len(ids)})
    print({v: row['eligible'] for v, row in output.items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('freeze', 'export', 'v1', 'v2', 'pair'))
    args = p.parse_args()
    if args.action in ('v1', 'v2'):
        evaluate(args.action)
    else:
        {'freeze': freeze, 'export': export, 'pair': paired}[args.action]()
