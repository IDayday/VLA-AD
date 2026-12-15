"""Replay fixed anchor substitutions on complete official NAVTEST v1 and v2."""

import argparse
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from readout import TASK, apply

sys.path.insert(0, str(TASK / 'src/edge_evening'))
from transfer_new import digest, read, unchanged


BASE = TASK / 'runtime/edge-full-controls'
BENCH = BASE / 'benchmark-v1/TEST/sft-g2'
TRAINS = BASE / 'trained-v1/sft-g2'
OLD = TASK / 'runtime/edge-target-explore'
ROOT = OLD / 'anchor-probe'
PACKAGE = TASK / 'delivery/edge-g2-94-92'
PLAN = TASK / 'research/edge-behavior-anchor-probe.md'
ANCHORS = {'bc-mean': ('bc-270991', 'bc-270992', 'bc-270993'),
           'bc-single': ('bc-270991',), 'drivor-single': ('drivor-v1-270991',)}
RULES = {ref + '-' + name: {'reference': ref, **rule} for ref in ANCHORS for name, rule in {
    'joint-a33': {'column': 'joint', 'epsilon': .008, 'alpha': 1 / 3},
    'joint-a50': {'column': 'joint', 'epsilon': .008, 'alpha': .5},
    'v1-e25-a33': {'column': 'v1', 'epsilon': .0025, 'alpha': 1 / 3},
    'v2-e80-a50': {'column': 'v2', 'epsilon': .008, 'alpha': .5},
}.items()}


def package():
    spec = importlib.util.spec_from_file_location('edge_anchor_base', PACKAGE / 'predict.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source(tag):
    p = TRAINS / tag / 'complete.json'
    weight = p.with_name('weights.pt')
    d = read(p)
    train = d['identity']
    if (d['status'] != 'FULL_A_WEIGHTS_FROZEN' or train['bone'] != 'sft-g2' or train['rows'] != 72075
            or train['width'] != 192 or train['epochs'] != 12 or train['steps'] != 27036
            or tag != f"{train['method']}-{train['seed']}" or digest(weight) != d['weights_sha256']):
        raise ValueError('The matched-budget base training checkpoint changed')
    return {'weights': str(weight.relative_to(TASK)), 'sha256': d['weights_sha256'], 'training_receipt': digest(p)}


def freeze():
    path = ROOT / 'freeze.json'
    tag_inputs = tuple(dict.fromkeys(k for names in ANCHORS.values() for k in names))
    identity = {'plan': digest(PLAN), 'program': digest(Path(__file__)), 'readout': digest(Path(__file__).with_name('readout.py')),
                'roster': 12146, 'source_refs': ANCHORS, 'rules': RULES,
                'common_proposals': digest(TASK / 'runtime/edge-credible-ties/cohorts/TEST/complete.json'),
                'original_policy': digest(PACKAGE / 'policy.json'), 'training': {tag: source(tag) for tag in tag_inputs}}
    if not path.is_file():
        unchanged(path, {'utc': datetime.now(timezone.utc).isoformat(), **identity})
    registered = read(path)
    if read_json_form(identity) != {k: v for k, v in registered.items() if k != 'utc'}:
        raise ValueError('Changed anchor trial after freeze')
    return registered


def read_json_form(data):
    import json
    return json.loads(json.dumps(data, allow_nan=False))


def export():
    import torch
    from physical_eval import assets

    locked = freeze()
    torch.set_num_threads(1)
    tokens, poses, _, scores, _ = assets('TEST')
    if len(set(tokens)) != 12146 or poses.shape != (12146, 65, 8, 3) or scores.shape != (12146, 64, 2):
        raise ValueError('Unexpected shared proposal prediction population')
    tags = tuple(locked['training'])
    same = {}
    sources = {}
    for tag in tags:
        p = BENCH / 'exports' / tag / 'official-predictions.json'
        r = read(p.with_name('official-complete.json'))
        ref = read(p)
        if (r['rows'] != len(tokens) or locked['training'][tag]['sha256'] != r['weights_sha256']
                or set(ref) != set(tokens) or digest(p) != r['official_predictions_sha256']):
            raise ValueError('The existing same-input direct trajectory changed')
        same[tag] = torch.from_numpy(np.array([ref[k] for k in tokens], dtype=np.float32))
        sources[tag] = digest(p)
    core = package().core
    references = {k: (same[names[0]] if len(names) == 1 else
                      core.decode(core.encode(torch.stack([same[n] for n in names], dim=1)).mean(1))).numpy()
                  for k, names in ANCHORS.items()}
    home = ROOT / 'NAVTEST'
    files = {}
    trial = {name: apply(np.concatenate((poses[:, :64], references[rule['reference']][:, None]), axis=1), scores, rule)
             for name, rule in RULES.items()}
    trial['bc-mean-pure'] = references['bc-mean']
    for model, points in trial.items():
        target = home / (model + '.json')
        if points.shape != (12146, 8, 3) or not np.isfinite(points).all():
            raise ValueError('Invalid complete observed command')
        unchanged(target, dict(zip(tokens.tolist(), points.tolist(), strict=True)))
        files[model] = digest(target)
    unchanged(home / 'exports.json', {'freeze': digest(ROOT / 'freeze.json'), 'outputs': files, 'old_refs': sources, 'rows': len(tokens)})


def validated_score(path, model, forecast, protocol):
    receipt = read(path)
    if (not receipt['full_split_covered'] or receipt['scenes'] != 12146 or receipt['protocol'] != protocol
            or receipt['predictions'][model]['sha256'] != forecast):
        raise ValueError('Different native NAVTEST requests or predictions')
    row = receipt['models'][model]
    ec = row['metric_counts'].get('two_frame_extended_comfort')
    if protocol == 'v2' and ec != 10040:
        raise ValueError('Unexpected number of native two-frame comfort cells')
    return {'value': row['value'], 'valid_EC': ec, 'forecast_sha256': forecast,
            'native_receipt_sha256': digest(path), 'native_receipt': str(path.relative_to(TASK))}


def complete(protocol):
    freeze()
    home = ROOT / 'NAVTEST'
    ex = read(home / 'exports.json')
    names = [k for k, r in RULES.items() if r['column'] in (protocol, 'joint')] + ['bc-mean-pure']
    files = {n: home / (n + '.json') for n in names}
    if any(digest(path) != ex['outputs'][key] for key, path in files.items()):
        raise ValueError('The frozen reference study candidates have changed')
    target = home / protocol
    if not target.exists():
        with TemporaryDirectory(dir=home) as tmp:
            staged = Path(tmp) / protocol
            cmd = [sys.executable, '-Bu', 'src/score_policies.py', '--protocol', protocol, '--split', 'TEST',
                   '--workers', '12', '--verify-scenes', '16', '--output', str(staged)]
            for name, path in files.items():
                cmd.extend(['--predictions', f'{name}={path}'])
            subprocess.run(cmd, cwd=TASK, check=True, env={**os.environ, 'MKL_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                           'OPENBLAS_NUM_THREADS': '1'})
            staged.rename(target)
    scores = {name: validated_score(target / 'complete.json', name, ex['outputs'][name], protocol) for name in names}
    exact = BENCH / f'edge-full-sft-g2-test-{protocol}/complete.json'
    pure = {name: validated_score(exact, seeds[0], ex['old_refs'][seeds[0]], protocol)
            for name, seeds in ANCHORS.items() if len(seeds) == 1}
    history = read(OLD / 'NAVTEST' / f'{protocol}-ledger.json')
    controls = {**pure, 'three-drivor-pure': history['fixed_reference']['drivor-mean'],
                'three-drivor-ungated-a33': history['fixed_reference']['same-epsilon-ungated'],
                'three-drivor-joint-a50': history['target_search']['joint-a50']}
    threshold = 94. if protocol == 'v1' else 92.
    every = {k: {**v, 'eligible': k in RULES and v['value'] >= threshold, 'rule': RULES.get(k)} for k, v in scores.items()}
    unchanged(home / f'{protocol}-ledger.json', {'protocol': protocol, 'threshold': threshold, 'strategies': every,
                                                'old_controls': controls, 'forecasts': digest(home / 'exports.json')})
    print(protocol, {k: v['value'] for k, v in every.items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('freeze', 'export', 'v1', 'v2'))
    action = p.parse_args().action
    if action in ('v1', 'v2'):
        complete(action)
    else:
        {'freeze': freeze, 'export': export}[action]()
