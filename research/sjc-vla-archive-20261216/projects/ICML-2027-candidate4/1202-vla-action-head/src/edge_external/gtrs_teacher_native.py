"""Bind one fixed reference-head policy to full NAVTEST native v2 before NavSafe."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from gtrs_teacher_actor import MatchedReadout, RELEASE, UNGATED
from gtrs_teacher_source import TASK, digest, read, utc, verify, write
from gtrs_teacher_training import ARMS, FORMAL

ACTOR = Path(__file__).with_name('gtrs_teacher_actor.py')
NAMES = {key: f'source-reference-{key}-ungated' for key in ARMS}
CONFIGS = {name: FORMAL / 'policies' / name / 'policy.json' for name in NAMES.values()}
SOURCE = FORMAL / 'official/TEST'


def lock(small=False):
    stage = FORMAL / ('smoke' if small else 'trained')
    arms = ('gtrs',) if small else ARMS
    if not small:
        complete = read(stage / 'complete.json')
    base = [RELEASE / name for name in ('policy.json', 'predict.py', 'edge_g2_core.py', 'verification.json')]
    required = {str(p.relative_to(TASK)): digest(p) for p in [*base, UNGATED, ACTOR]}
    frozen = {}
    for key in arms:
        weights = stage / f'{key}.pt'
        proof = stage / f'{key}.json'
        if not small:
            verify(proof, complete['arms'][key])
        verify(weights, read(proof)['weights'])
        cfg = CONFIGS[NAMES[key]] if not small else stage / 'policy.json'
        cfg.parent.mkdir(exist_ok=True, parents=True)
        expected = {'name': NAMES[key], 'weight': str(weights.relative_to(TASK)), 'weight_sha256': digest(weights),
                    'teacher_role': 'offline targets only', 'dependencies': required,
                    'rule': {'epsilon': .008, 'direct_weight': 1/3, 'support_gate': False}}
        if cfg.exists() and read(cfg) != expected:
            raise ValueError('An existing frozen NAVSIM configuration cannot change')
        if not cfg.exists():
            write(cfg, expected)
        frozen[NAMES[key]] = digest(cfg)
    if small:
        return cfg
    path = FORMAL / 'frozen-policy.json'
    if path.exists():
        if read(path)['policies'] != frozen:
            raise ValueError('Frozen GTRS and equal student NAVSIM actors changed')
    else:
        original = read(RELEASE / 'verification.json')
        write(path, {'policies': frozen, 'selection': NAMES['gtrs'], 'decision': 'Preselected by the source teacher difference',
                     'backbone_sha256': original['backbone']['weights_sha256'], 'frozen_utc': utc(),
                     'training': digest(stage / 'complete.json')})


def export(small=False):
    import torch

    sys.path[:0] = [str(TASK / 'src/edge_proposals'), str(TASK / 'src/edge_evening'), str(TASK / 'src')]
    from full_eval import external_observation

    torch.set_num_threads(8)
    if small:
        cfg = lock(True)
        configs = {NAMES['gtrs']: cfg}
        state = TASK / 'runtime/edge-expert-distill/features/state.npz'
        with np.load(state, allow_pickle=False) as db:
            inputs = [np.array(np.load(state.with_name(k + '.npy'), mmap_mode='r')[:2]) for k in ('z', 'query')]
            out = MatchedReadout(configs).details(*inputs, db['aux'][:2])[NAMES['gtrs']].numpy()
        if out.shape != (2, 8, 3) or not np.isfinite(out).all():
            raise ValueError('Invalid single-model actor command')
        path = FORMAL / 'smoke/actor-poses.npy'
        np.save(path, out, allow_pickle=False)
        write(path.with_suffix('.json'), {'shape': list(out.shape), 'smoke_model': digest(cfg), 'poses': digest(path)})
        return
    lock()
    frozen_path = FORMAL / 'frozen-policy.json'
    frozen = read(frozen_path)
    for name, config in CONFIGS.items():
        verify(config, frozen['policies'][name])
    past, aux, proof = external_observation('sft-g2', 'TEST')
    if len(past.tokens) != 12146:
        raise ValueError('Incomplete formal NAVTEST feature coverage')
    actors = MatchedReadout(CONFIGS)
    plans = {key: [] for key in CONFIGS}
    for offset in range(0, len(aux), 48):
        idx = np.arange(offset, min(offset + 48, len(aux)))
        x = past.gather(idx)
        details = actors.details(x['z'], x['query'], aux[idx])
        for name, result in details.items():
            plans[name].append(result.numpy())
    SOURCE.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, blocks in plans.items():
        poses = np.concatenate(blocks)
        if poses.shape != (len(aux), 8, 3) or not np.isfinite(poses).all():
            raise ValueError(f'Invalid frozen actor outputs: {name}')
        file = SOURCE / (name + '.json')
        tmp = file.with_suffix('.pending')
        with tmp.open('w') as handle:
            json.dump(dict(zip(past.tokens.tolist(), poses.tolist(), strict=True)), handle, allow_nan=False, separators=(',', ':'))
        tmp.replace(file)
        files[name] = digest(file)
    write(SOURCE / 'exports.json', {'bound': digest(frozen_path), 'source': proof, 'rows': len(aux),
                                   'files': files, 'aliases': {name: name for name in plans}})


def score():
    sys.path[:0] = [str(TASK / 'src/edge_evening'), str(TASK / 'src')]
    import official

    official.ROOT = FORMAL
    official.score('TEST', 'v2')
    proof = read(SOURCE / 'v2-verified.json')
    if proof['rows'] != 12146 or set(proof['scores']) != set(CONFIGS):
        raise ValueError('Need all complete official v2 matched students')
    native = read(SOURCE / 'native-v2/complete.json')
    extended = native['models'][NAMES['gtrs']]['metric_counts']['two_frame_extended_comfort']
    if extended < 6000:
        raise ValueError('Incomplete native NAVTEST cross-frame comfort')
    qualifies = proof['scores'][NAMES['gtrs']] >= 92
    write(SOURCE / 'B-decision.json', {'qualifies': qualifies, 'rows': proof['rows'], 'scores': proof['scores'],
          'candidate': NAMES['gtrs'], 'native': digest(SOURCE / 'v2-verified.json'), 'extended_comfort_rows': extended,
          'frozen': digest(FORMAL / 'frozen-policy.json'), 'checked_utc': utc()})
    if qualifies:
        write(SOURCE / 'B-eligible.json', read(SOURCE / 'B-decision.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('lock', 'export', 'score'))
    parser.add_argument('--small', action='store_true')
    args = parser.parse_args()
    if args.action == 'score':
        score()
    else:
        {'lock': lock, 'export': export}[args.action](args.small)
