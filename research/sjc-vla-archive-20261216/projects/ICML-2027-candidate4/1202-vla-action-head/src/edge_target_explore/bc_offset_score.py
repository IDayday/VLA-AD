"""Score the two matched short continuations using their actual native replay commands."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from anchor_explore import PACKAGE, package, validated_score
from bc_expand import AMEND, BC
from bc_offset import expanded_weights
from bc_offset_data import EXPANSION, GROUPS, ROOT, TASK, bind, digest, read, unchanged
from readout import apply
from recording_selection import per_scene


POLICIES = {'bc-paired-clean-a33': 'clean', 'bc-paired-offset-a33': 'moved'}
EXPANDED = 'bc-expanded-joint-a33'
HOME = ROOT / 'NAVTEST'


def trajectories():
    from physical_eval import assets
    from bc_expand import array

    torch.set_num_threads(1)
    completed = ROOT / 'trained/complete.json'
    fit = read(completed)
    if set(fit['arms']) != {f'{arm}/{seed}' for arm in GROUPS for seed in BC}:
        raise ValueError('The matched short training grid is incomplete')
    tokens, proposals, _, scores, _ = assets('TEST')
    sorted_raw = {token: row for row, token in enumerate(array('TEST', 'token').astype(str))}
    take = np.asarray([sorted_raw[token] for token in tokens], dtype=int)
    if len(np.unique(take)) != 12146 or proposals.shape != (12146, 65, 8, 3):
        raise ValueError('The original complete 64 proposals are no longer available')
    core = package().core
    actor = Path(__file__).with_name('anchor_actor.py')
    programs = {'base-predict': bind(PACKAGE / 'predict.py'), 'base-policy': bind(PACKAGE / 'policy.json'),
                'core': bind(PACKAGE / 'edge_g2_core.py'), 'readout': bind(Path(__file__).with_name('readout.py'))}
    result = {}
    for policy, arm in POLICIES.items():
        references = []
        weights = []
        plans = []
        for seed in BC:
            row = fit['arms'][f'{arm}/{seed}']
            train, forecast = (TASK / row[k]['path'] for k in ('train', 'forecast'))
            train_doc, forecast_doc = read(train), read(forecast)
            cache = TASK / forecast_doc['predictions']['path']
            weight = bind(train.with_name('weights.pt'))
            if (row['train'] != bind(train) or row['forecast'] != bind(forecast) or bind(cache) != forecast_doc['predictions']
                    or forecast_doc['rows'] != len(tokens) or train_doc['weights'] != weight['sha256']
                    or forecast_doc['weights'] != weight['sha256'] or train_doc['identity']['initialization'] != bind(expanded_weights(seed))):
                raise ValueError('The held native reference forecast changed or was produced from a different weight')
            plans.append(forecast_doc['observations'])
            references.append(torch.from_numpy(np.load(cache, allow_pickle=False)[take]))
            weights.append(weight)
        if len(set(plans)) != 1:
            raise ValueError('The three references did not use the same causal G2 observation cache')
        direct = core.decode(core.encode(torch.stack(references, dim=1)).mean(1)).numpy()
        command = apply(np.concatenate((proposals[:, :64], direct[:, None]), axis=1), scores, AMEND)
        if command.shape != (12146, 8, 3) or not np.isfinite(command).all():
            raise ValueError('A fixed paired continuation does not emit every actual action')
        prediction = HOME / (policy + '.json')
        signature = ROOT / 'policies' / policy / 'policy.json'
        unchanged(prediction, dict(zip(tokens.tolist(), command.tolist(), strict=True)))
        unchanged(signature, {'rule': AMEND, 'programs': programs, 'reference_weights': weights, 'mode': 'joint-a33'})
        unchanged(signature.with_name('hug-entry.json'), {'kind': 'custom', 'method': policy, 'weights': str(signature),
                  'weights_sha256': digest(signature), 'plugin': str(actor), 'plugin_sha256': digest(actor)})
        result[policy] = {'prediction': bind(prediction), 'policy': bind(signature), 'actor': bind(actor),
                          'trained': bind(completed), 'causal_observations': plans[0]}
    unchanged(HOME / 'forecasts.json', {'strategies': result, 'rows': len(tokens)})


def native(protocol):
    prepared = HOME / 'forecasts.json'
    drafts = read(prepared)['strategies']
    files = {k: HOME / (k + '.json') for k in POLICIES}
    if not all(bind(p) == drafts[k]['prediction'] for k, p in files.items()):
        raise ValueError('A fixed native trajectory file changed')
    output = HOME / protocol
    if not output.exists():
        with TemporaryDirectory(dir=HOME) as folder:
            scratch = Path(folder) / protocol
            command = [sys.executable, '-Bu', 'src/score_policies.py', '--protocol', protocol, '--split', 'TEST',
                       '--workers', '10', '--verify-scenes', '16', '--output', str(scratch)]
            for key, traj in files.items():
                command.extend(['--predictions', f'{key}={traj}'])
            subprocess.run(command, cwd=TASK, check=True, env={**os.environ, 'OMP_NUM_THREADS': '1',
                           'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
            scratch.rename(output)
    receipt = output / 'complete.json'
    current = read(receipt)
    parent = EXPANSION / 'NAVTEST' / protocol
    initial_doc = parent / 'complete.json'
    initial = read(initial_doc)
    baseline = read(parent.parent / 'forecasts.json')['strategies'][EXPANDED]['NAVTEST']
    values = {k: validated_score(receipt, k, drafts[k]['prediction']['sha256'], protocol) for k in POLICIES}
    values[EXPANDED] = validated_score(initial_doc, EXPANDED, baseline['sha256'], protocol)
    plain = per_scene(parent, initial, EXPANDED)
    recordings, groups, counts = np.unique(plain.log_name.str.rsplit('_', n=2).str[0], return_inverse=True, return_counts=True)
    if len(plain) != 12146 or len(recordings) != 44:
        raise ValueError('Expected the complete 44-recording benchmark')
    rng = np.random.default_rng(271566)
    boot = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=10000)
    per = {EXPANDED: plain.score.to_numpy()}
    for key in POLICIES:
        now = per_scene(output, current, key)
        if not now.index.equals(plain.index):
            raise ValueError('A native variant does not have the same official causal observations')
        per[key] = now.score.to_numpy()
    contrasts = {}
    for a, b in (('bc-paired-offset-a33', 'bc-paired-clean-a33'), ('bc-paired-offset-a33', EXPANDED),
                 ('bc-paired-clean-a33', EXPANDED)):
        gaps = 100 * (per[a] - per[b])
        sample = (boot @ np.bincount(groups, weights=gaps)) / (boot @ counts)
        contrasts[f'{a} minus {b}'] = {'value': float(gaps.mean()), 'ci95': np.quantile(sample, [.025, .975]).tolist()}
    threshold = 94. if protocol == 'v1' else 92.
    eligibility = {k: v['value'] >= threshold for k, v in values.items()}
    unchanged(HOME / f'{protocol}-accepted.json', {'native': bind(receipt), 'expanded': bind(initial_doc),
              'forecasts': bind(prepared), 'values': values, 'paired': contrasts, 'eligibility': eligibility,
              'role': 'A' if protocol == 'v1' else 'B', 'cutoff': threshold, 'protocol': protocol, 'recordings': len(recordings)})
    print(values, contrasts, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('forecasts', 'v1', 'v2'))
    option = parser.parse_args().phase
    if option == 'forecasts':
        trajectories()
    else:
        native(option)
