"""Freeze and replay hard and one-sixth readouts of the exact same BC-nearest candidate."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from anchor_explore import ROOT as ANCHOR, TASK, digest, read, unchanged, validated_score
from readout import apply
from recording_selection import per_scene


ROOT = TASK / 'runtime/edge-target-explore/bc-less-pull'
NAME_HARD = 'anchor-bc-mean-hard-control'
NAME_SMALL = 'bc-mean-joint-a16'
CONTROL = 'bc-mean-joint-a33'
PURE = 'bc-mean-pure'
MODELS = {NAME_HARD: 0., NAME_SMALL: 1 / 6}
RULE = {'column': 'joint', 'epsilon': .008, 'reference': 'bc-mean'}
PLAN = TASK / 'research/edge-bc-less-pull.md'


def freeze():
    receipt = ANCHOR / 'NAVTEST/exports.json'
    evidence = {'forecast': digest(receipt), 'science': digest(PLAN), 'script': digest(Path(__file__)),
                'readout': digest(Path(__file__).with_name('readout.py')), 'policy': RULE, 'fixed_alphas': MODELS,
                'closed_hug_reference': digest(ANCHOR / 'hug-full-accepted.json')}
    dst = ROOT / 'freeze.json'
    if not dst.is_file():
        unchanged(dst, {**evidence, 'utc': datetime.now(timezone.utc).isoformat()})
    if {k: v for k,v in read(dst).items() if k != 'utc'} != evidence:
        raise ValueError('Frozen comparison changed after planning')


def export():
    from physical_eval import assets

    freeze()
    tokens, p, _, q, _ = assets('TEST')
    source = ANCHOR / 'NAVTEST'
    old = read(source / 'exports.json')
    pure, baseline = [source / (k + '.json') for k in (PURE, CONTROL)]
    if any(digest(f) != old['outputs'][f.stem] for f in (pure, baseline)) or len(set(tokens)) != 12146:
        raise ValueError('Unpaired native BC reference and candidate cohort')
    observed = read(pure)
    ref = np.asarray([observed[k] for k in tokens], dtype=np.float32)
    menu = np.concatenate((p[:, :64], ref[:, None]), axis=1)
    old_actual = read(baseline)
    original = np.array([old_actual[k] for k in tokens], dtype=np.float32)
    if not np.array_equal(original, apply(menu, q, {**RULE, 'alpha': 1/3})):
        raise ValueError('Changed the fixed near-best candidate or its original one-third interpolation')
    results = {}
    for name, alpha in MODELS.items():
        p = ROOT / 'NAVTEST' / (name + '.json')
        action = apply(menu, q, {**RULE, 'alpha': alpha})
        unchanged(p, dict(zip(tokens.tolist(), action.tolist(), strict=True)))
        magnitude = np.linalg.norm(action[..., :2] - original[..., :2], axis=-1).max(1)
        results[name] = {'predictions': digest(p), 'max_xy_change_over_half_m': int((magnitude > .5).sum()),
                         'median_case_max_xy_change_m': float(np.median(magnitude))}
    unchanged(ROOT/'NAVTEST/exports.json', {'complete': len(tokens), 'inputs': digest(ROOT/'freeze.json'), 'outputs': results})


def evaluate(version):
    freeze()
    home = ROOT / 'NAVTEST'
    inputs = read(home / 'exports.json')
    forecasts = {k: home / (k + '.json') for k in MODELS}
    if inputs['inputs'] != digest(ROOT/'freeze.json') or any(digest(x) != inputs['outputs'][k]['predictions'] for k,x in forecasts.items()):
        raise ValueError('Frozen actual trajectories changed')
    native = home / version
    if not native.is_dir():
        with TemporaryDirectory(dir=home) as d:
            staged = Path(d) / 'native'
            cmd = [sys.executable,'-Bu','src/score_policies.py','--protocol',version,'--split','TEST',
                   '--workers','10','--verify-scenes','16','--output',str(staged)]
            for k,p in forecasts.items():
                cmd.extend(['--predictions',f'{k}={p}'])
            subprocess.run(cmd, check=True,cwd=TASK,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
            staged.rename(native)
    complete = native / 'complete.json'
    results = {k: validated_score(complete,k,digest(p),version) for k,p in forecasts.items()}
    old = ANCHOR / 'NAVTEST' / version
    ref = per_scene(old,read(old/'complete.json'),CONTROL)
    vv2 = ANCHOR/'NAVTEST/v2'
    p = per_scene(vv2,read(vv2/'complete.json'),CONTROL)
    recordings, groups, counts = np.unique(p.log_name.str.rsplit('_',n=2).str[0],return_inverse=True,return_counts=True)
    if len(recordings) != 44 or not p.index.equals(ref.index):
        raise ValueError('Wrong native comparison support')
    draw = np.random.default_rng(271593).multinomial(len(recordings),np.full(len(recordings),1/len(recordings)),size=10000)
    for k,v in results.items():
        cur = per_scene(native,read(complete),k)
        if not cur.index.equals(ref.index):
            raise ValueError('Physical forecasts no longer use a matched actor cohort')
        delta = 100*(cur.score.to_numpy()-ref.score.to_numpy())
        b = (draw @ np.bincount(groups,weights=delta))/(draw @ counts)
        v.update(rule={**RULE,'alpha':MODELS[k]}, eligible=v['value']>=(94. if version=='v1' else 92.),
                 against_one_third={'difference':float(delta.mean()),'ci95':np.quantile(b,[.025,.975]).tolist()})
    unchanged(home/f'{version}-ledger.json', {'n':len(ref),'recordings':len(recordings),'reference':digest(old/'complete.json'), 'strategies':results})
    print(version,results,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','export','v1','v2'))
    phase=parser.parse_args().action
    if phase in ('v1','v2'):
        evaluate(phase)
    else:
        {'freeze':freeze,'export':export}[phase]()
