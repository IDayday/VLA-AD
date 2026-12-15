"""Score two fixed slot orders with the same 64 proposals, count and three BC references."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import bc_permutation as replay
from anchor_explore import ROOT as ORIGINAL, TASK, digest, read, unchanged
from bc_expand import SOURCE, array, atomic_file, bind, verified_npy
from bc_permutation_actor import eligibility, nearest_slots
from bc_slot_prior_actor import Actor, choose
from readout import apply
from recording_selection import per_scene


ROOT = TASK / 'runtime/edge-target-explore/bc-fixed-slot-prior'
SOURCE_PRIOR = TASK / 'runtime/edge-dense-opportunity/data'
SCALE = TASK / 'runtime/edge-scale-support'
PLAN = TASK / 'research/edge-bc-fixed-slot-prior.md'
ACTOR = Path(__file__).with_name('bc_slot_prior_actor.py')
MODELS = ('bc-fixed-source-slot-order', 'bc-fixed-uniform-slot-order')
RULE = {'column': 'joint', 'epsilon': .008, 'alpha': 1 / 3}


def lock():
    packed = SCALE / 'packed'
    data = read(SOURCE_PRIOR / 'complete.json')
    roster = packed / 'tokens.npy'
    path = SOURCE_PRIOR / 'prior.npy'
    receipts = read(packed / 'complete.json')
    training = read(SOURCE / 'complete.json')
    a = verified_npy(SOURCE, training, 'fit-rows.npy')
    expected = array('TRAIN', 'token')[a].astype(str)
    weight = TASK / 'delivery/edge-g2-94-92/weights/six-components.pt'
    network = read(SCALE / 'trained/six-components/complete.json')
    captures = SCALE / 'actions-complete.json'
    if (data['rows'] != 72075 or network['identity']['rows'] != 72075
            or len(np.unique(array('TRAIN', 'session')[a])) != 85
            or data['source'] != digest(packed / 'complete.json') or data['generator_source'] != digest(captures)
            or data['reference'] != digest(weight) or network['weights_sha256'] != data['reference']
            or data['parts']['prior'] != digest(path) or receipts['files']['tokens.npy'] != digest(roster)
            or not np.array_equal(np.load(roster, allow_pickle=False).astype(str), expected)):
        raise ValueError('Require original full A predictions and the exact same deployed six-component scorer')
    confidence = np.load(path, mmap_mode='r', allow_pickle=False)
    if confidence.shape != (72075, 64, 2) or not np.isfinite(confidence).all():
        raise ValueError('Missing either of the original two source prediction columns')
    frequency = eligibility(confidence, RULE).sum(0)
    means = confidence.mean(0, dtype=np.float64)
    order = np.lexsort((np.arange(64), -means.mean(-1), -frequency))
    uniform = np.random.default_rng(271589).permutation(64)
    original = read(replay.REFERENCE)
    entries = {}
    for name, ranked in zip(MODELS, (order, uniform), strict=True):
        file = ROOT / 'policies' / name / 'policy.json'
        unchanged(file, {**original, 'slot_order': ranked.tolist(), 'mode': name})
        entries[name] = {'policy': bind(file), 'slot_order': ranked.tolist()}
    v = {'arms': entries, 'rule': RULE, 'plan': bind(PLAN), 'source_scorer': bind(weight), 'source_predictions': bind(path),
         'source_receipts': {'predictions': bind(SOURCE_PRIOR / 'complete.json'), 'causal_capture': bind(captures),
                             'train_roster': bind(roster), 'trained': bind(SCALE / 'trained/six-components/complete.json')},
         'rows': 72075, 'recordings': 85, 'source_slot_counts': frequency.tolist(), 'source_slot_two_means': means.tolist(),
         'uniform_seed': 271589, 'same_count_uses_current_observation': True}
    unchanged(ROOT / 'frozen.json', v)
    print('fixed source top 12', order[:12], frequency[order[:12]], flush=True)
    return v


def action(paths, scores, order, rule, original):
    commands, learn, admitted, selected = choose(paths, scores, order, rule)
    original_slots = nearest_slots(paths, scores, learn)
    same_count = np.array_equal(admitted.sum(1), learn.sum(1))
    if not same_count or not np.isfinite(commands).all():
        raise ValueError('The per-observation eligibility size or physical command changed unexpectedly')
    changed = np.linalg.norm((commands - original)[..., :2], axis=-1).max(1)
    diagnostic = {'rows': len(paths), 'same_count_every_row': True,
                  'candidate_slot_changed': int((selected != original_slots).sum()),
                  'candidate_slot_change_rate': float((selected != original_slots).mean()),
                  'any_eligible_slot_changed': int(np.any(learn != admitted, axis=1).sum()),
                  'waypoint_change_gt_025m': int((changed > .25).sum()), 'waypoint_change_gt_05m': int((changed > .5).sum()),
                  'waypoint_max_change_median': float(np.median(changed))}
    return commands, diagnostic


def export():
    from physical_eval import assets

    frozen = lock()
    tokens, original_paths, _, scores, _ = assets('TEST')
    if len(tokens) != 12146 or len(set(tokens)) != len(tokens):
        raise ValueError('Expected all official real target observations')
    native = ORIGINAL / 'NAVTEST'
    roster = read(native / 'exports.json')['outputs']
    aligned = []
    for name in ('bc-mean-pure', replay.BASE):
        file = native / (name + '.json')
        if digest(file) != roster[name]:
            raise ValueError('Changed already accepted original commands')
        data = read(file)
        aligned.append(np.asarray([data[k] for k in tokens], dtype=np.float32))
    ref, baseline = aligned
    paths = np.concatenate((original_paths[:, :64], ref[:, None]), axis=1)
    if not np.array_equal(apply(paths, scores, RULE), baseline):
        raise ValueError('Original readout does not reproduce on the exact same snapshots')
    tracked = {}
    learned = eligibility(scores, RULE)
    details = {'tokens': tokens, 'count': learned.sum(1), 'learned': nearest_slots(paths, scores, learned)}
    for name, variant in frozen['arms'].items():
        plan, stats = action(paths, scores, variant['slot_order'], RULE, baseline)
        dest = ROOT / 'NAVTEST' / (name + '.json')
        unchanged(dest, dict(zip(tokens.tolist(), plan.tolist(), strict=True)))
        tracked[name] = {**stats, 'predictions': bind(dest), 'policy': variant['policy']}
        details[name] = choose(paths, scores, variant['slot_order'], RULE)[3]
    loc = ROOT / 'NAVTEST/scene-slots.npz'
    if loc.is_file():
        with np.load(loc, allow_pickle=False) as previously:
            if set(previously.files) != set(details) or any(not np.array_equal(previously[k], v) for k, v in details.items()):
                raise ValueError('Changed individual observed chosen-slot audit')
    else:
        atomic_file(loc, lambda f: np.savez_compressed(f, **details))
    unchanged(ROOT / 'NAVTEST/exports.json', {'models': tracked, 'per_scene_slots': bind(loc), 'frozen': bind(ROOT/'frozen.json')})
    print(tracked, flush=True)


def native(protocol):
    original = ORIGINAL / 'NAVTEST'
    recording_home = original / 'v2'
    observed = per_scene(recording_home, read(recording_home / 'complete.json'), replay.BASE)['log_name']
    def scene(directory, doc, arm):
        atlas = per_scene(directory, doc, arm)
        if not atlas.index.equals(observed.index):
            raise ValueError('The full source recording identities do not match the requested original test scene tokens')
        return atlas.assign(log_name=observed)
    with patch.multiple(replay, ROOT=ROOT, ARMS=MODELS, per_scene=scene):
        replay.native(protocol)
    reference = {replay.BASE: original / protocol,
                 **{arm: replay.ROOT / 'NAVTEST' / protocol for arm in replay.ARMS}}
    local = ROOT / 'NAVTEST' / protocol
    manifests = {name: read(folder/'complete.json') for name, folder in reference.items()}
    profile = read(local/'complete.json')
    _, index, counts = np.unique(observed.str.rsplit('_', n=2).str[0], return_inverse=True, return_counts=True)
    if len(counts) != 44 or len(observed) != 12146:
        raise ValueError('Expected all 44 original NAVTEST groups')
    draws = np.random.default_rng(271590).multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=10000)
    contrast = {}
    for fixed in MODELS:
        scores = scene(local, profile, fixed).score.to_numpy()
        contrast[fixed] = {}
        for name, folder in reference.items():
            gap = 100 * (scores - scene(folder, manifests[name], name).score.to_numpy())
            sample = (draws @ np.bincount(index, weights=gap)) / (draws @ counts)
            contrast[fixed][name] = {'fixed_minus_reference': float(gap.mean()), 'ci95': np.quantile(sample, [.025,.975]).tolist()}
    result = {'protocol': protocol, 'native': bind(local/'complete.json'), 'recordings': len(counts), 'scenes': len(observed),
              'references': {name: bind(folder/'complete.json') for name, folder in reference.items()}, 'paired': contrast}
    unchanged(ROOT / 'NAVTEST' / f'{protocol}-with-permutation.json', result)
    print(result, flush=True)


def waymo():
    frozen = lock()
    adapter = {**frozen, 'arms': {k: {**row, 'permutation': row['slot_order']} for k, row in frozen['arms'].items()}}
    with patch.multiple(replay, ROOT=ROOT, FIRST=MODELS[0], ACTOR=ACTOR, Actor=Actor, lock=lambda: adapter, action=action):
        replay.waymo()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('lock', 'export', 'waymo', 'v1', 'v2'))
    command = p.parse_args().action
    if command in ('v1', 'v2'):
        native(command)
    else:
        {'lock': lock, 'export': export, 'waymo': waymo}[command]()
