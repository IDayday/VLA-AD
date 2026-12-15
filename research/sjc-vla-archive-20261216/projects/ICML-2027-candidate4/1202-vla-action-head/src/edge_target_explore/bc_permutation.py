"""Maintain exact slots and three seeds for the matched learned-score permutation control."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from anchor_explore import PACKAGE, ROOT as ANCHOR, TASK, digest, read, unchanged, validated_score
from bc_expand import bind
from bc_permutation_actor import Actor, eligibility, nearest_slots, permuted_readout
from readout import apply
from recording_selection import per_scene


ROOT = TASK / 'runtime/edge-target-explore/bc-score-permutation'
PLAN = TASK / 'research/edge-bc-score-permutation.md'
REFERENCE = TASK / 'runtime/edge-evening/policies/anchor-bc-mean-joint-a33/policy.json'
ACTOR = Path(__file__).with_name('bc_permutation_actor.py')
SEEDS = (271581, 271582, 271583)
ARMS = {f'bc-score-permuted-s{seed}': seed for seed in SEEDS}
FIRST = next(iter(ARMS))
BASE = 'bc-mean-joint-a33'
WAYMO_BASE = 'anchor-' + BASE


def lock():
    original = read(REFERENCE)
    allowed = {k: original['rule'][k] for k in ('column', 'epsilon', 'alpha')}
    if allowed != {'column': 'joint', 'epsilon': .008, 'alpha': 1 / 3} or len(original['reference_weights']) != 3:
        raise ValueError('Expected the actual same three-BC mixed original')
    for item in (*original['programs'].values(), *original['reference_weights']):
        if bind(TASK / item['path']) != item:
            raise ValueError('Changed original generator, readout or direct reference')
    locked = {}
    for name, seed in ARMS.items():
        permutation = np.random.default_rng(seed).permutation(64).tolist()
        if permutation == list(range(64)):
            raise ValueError('An unchanged permutation is invalid')
        location = ROOT / 'policies' / name / 'policy.json'
        unchanged(location, {**original, 'seed': seed, 'mode': 'matched-slot-permutation', 'permutation': permutation})
        entry = location.with_name('hug-entry.json')
        unchanged(entry, {'kind': 'custom', 'method': name, 'weights': str(location), 'weights_sha256': digest(location),
                          'plugin': str(ACTOR), 'plugin_sha256': digest(ACTOR)})
        locked[name] = {'policy': bind(location), 'entry': bind(entry), 'seed': seed, 'permutation': permutation}
    dst = ROOT / 'frozen.json'
    unchanged(dst, {'plan': bind(PLAN), 'actor': bind(ACTOR), 'source_original': bind(REFERENCE), 'arms': locked,
                    'single_prespecified_HUG': FIRST, 'rule': allowed, 'source_weights': original['reference_weights']})
    return read(dst)


def action(paths, original_scores, permutation, rule, baseline):
    original_mask = eligibility(original_scores, rule)
    result, mask, new = permuted_readout(paths, original_scores, permutation, rule)
    counts = mask.sum(1)
    if not np.array_equal(mask, original_mask[:, permutation]) or not np.array_equal(counts, original_mask.sum(1)):
        raise ValueError('The candidate eligibility was not permuted one-to-one')
    old = nearest_slots(paths, original_scores, original_mask)
    jump = np.linalg.norm((result - baseline)[..., :2], axis=-1).max(1)
    values, count = np.unique(counts, return_counts=True)
    report = {'rows': len(paths), 'equal_mask_after_permutation': True, 'same_count_every_row': True,
              'eligible_count_histogram': {str(k): int(v) for k, v in zip(values, count, strict=True)},
              'candidate_slot_changed': int((old != new).sum()), 'retained_original_eligible': int(mask[np.arange(len(new)), old].sum()),
              'actual_command_changed': int(np.any(result != baseline, axis=(1, 2)).sum()),
              'waypoint_change_over_025m': int((jump > .25).sum()), 'waypoint_change_over_half_m': int((jump > .5).sum()),
              'waypoint_change_over_1m': int((jump > 1.).sum()), 'median_case_max_change_m': float(np.median(jump))}
    return result, report


def offline():
    from physical_eval import assets
    freeze = lock()
    torch.set_num_threads(1)
    tokens, candidates, _, scores, _ = assets('TEST')
    parent = ANCHOR / 'NAVTEST'
    arm_names = ('bc-mean-pure', BASE)
    raw = {name: read(parent / (name + '.json')) for name in arm_names}
    for name in arm_names:
        if set(raw[name]) != set(tokens) or digest(parent / (name + '.json')) != read(parent / 'exports.json')['outputs'][name]:
            raise ValueError('The already native-scored baseline or same reference command changed')
    pure, baseline = (np.asarray([raw[name][tok] for tok in tokens], np.float32) for name in arm_names)
    paths = np.concatenate((candidates[:, :64], pure[:, None]), axis=1)
    rule = freeze['rule']
    if len(tokens) != 12146 or not np.array_equal(apply(paths, scores, rule), baseline):
        raise ValueError('The original fully matched forecast does not reproduce bitwise')
    home = ROOT / 'NAVTEST'
    audit = {}
    for name, prep in freeze['arms'].items():
        command, report = action(paths, scores, prep['permutation'], rule, baseline)
        file = home / (name + '.json')
        unchanged(file, dict(zip(tokens.tolist(), command.tolist(), strict=True)))
        audit[name] = {**report, 'predictions': bind(file), 'policy': prep['policy']}
    unchanged(home / 'exports.json', {'models': audit, 'rows': len(tokens), 'froze': bind(ROOT / 'frozen.json'),
                                      'original': bind(parent / (BASE + '.json'))})
    timing = home / 'readout-timing.json'
    if not timing.is_file():
        section = slice(0, 384)
        p, q = paths[section], scores[section]
        replay = np.asarray(freeze['arms'][FIRST]['permutation'])
        samples = [[], []]
        for repeat in range(25):
            for index in (range(2) if repeat % 2 == 0 else reversed(range(2))):
                tick = perf_counter()
                if index == 0:
                    apply(p, q, rule)
                else:
                    permuted_readout(p, q, replay, rule)
                samples[index].append((perf_counter() - tick) * 1000)
        old_ms, new_ms = [float(np.median(series)) for series in samples]
        unchanged(timing, {'actual_observations': len(p), 'repeats': 25, 'threads': torch.get_num_threads(),
                           'original_readout_batch_ms_median': old_ms, 'permuted_readout_batch_ms_median': new_ms,
                           'delta_us_per_observation': (new_ms - old_ms) * 1000 / len(p),
                           'scope': 'readout including score permutation, excludes unchanged VLM, generator and three BC forward passes'})
    print(audit, flush=True)


def native(protocol):
    home = ROOT / 'NAVTEST'
    registration = read(home / 'exports.json')['models']
    files = {name: home / (name + '.json') for name in ARMS}
    if any(bind(p) != registration[name]['predictions'] for name, p in files.items()):
        raise ValueError('A true permuted command no longer matches the accepted geometry')
    destination = home / protocol
    if not destination.exists():
        with TemporaryDirectory(dir=home) as folder:
            staged = Path(folder) / protocol
            cmd = [sys.executable, '-Bu', 'src/score_policies.py', '--protocol', protocol, '--split', 'TEST',
                   '--workers', '10', '--verify-scenes', '16', '--output', str(staged)]
            for name, path in files.items():
                cmd.extend(['--predictions', f'{name}={path}'])
            subprocess.run(cmd, cwd=TASK, check=True, env={**os.environ, 'OMP_NUM_THREADS': '1',
                           'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
            staged.rename(destination)
    receipt = destination / 'complete.json'
    current = read(receipt)
    reference = ANCHOR / 'NAVTEST' / protocol
    baseline = per_scene(reference, read(reference / 'complete.json'), BASE)
    names, groups, sizes = np.unique(baseline.log_name.str.rsplit('_', n=2).str[0], return_inverse=True, return_counts=True)
    if len(names) != 44:
        raise ValueError('Wrong recording clustering for the matched original')
    draws = np.random.default_rng(271584).multinomial(len(names), np.full(len(names), 1 / len(names)), size=10000)
    outcome = {}
    for name, row in registration.items():
        model = validated_score(receipt, name, row['predictions']['sha256'], protocol)
        selected = per_scene(destination, current, name)
        if not selected.index.equals(baseline.index):
            raise ValueError('Same-scene native replay requires original causal observations')
        gaps = 100 * (baseline.score.to_numpy() - selected.score.to_numpy())
        sample = (draws @ np.bincount(groups, weights=gaps)) / (draws @ sizes)
        outcome[name] = {**model, 'learned_minus_permuted': float(gaps.mean()),
                         'ci95': np.quantile(sample, [.025, .975]).tolist()}
    unchanged(home / f'{protocol}-accepted.json', {'scope': 'causal matched actions, inferred score-slot alignment',
              'native': bind(receipt), 'original_native': bind(reference / 'complete.json'), 'variants': outcome,
              'recordings': len(names), 'coverage': len(baseline)})
    print(protocol, outcome, flush=True)


def waymo():
    OUT = TASK / 'runtime/edge-waymo'
    HEADS = OUT / 'extensions/heads'

    freeze = lock()
    shell = ['bash', str(TASK / 'src/edge_waymo/run_extension.sh')]
    for name, row in freeze['arms'].items():
        subprocess.run([*shell, 'freeze', name, '--weights', row['policy']['path'], '--program', str(ACTOR),
                        '--proof', str(ROOT / 'frozen.json'), '--weight-sha', row['policy']['sha256']], cwd=TASK, check=True)
    feature_file = OUT / 'extensions/dlc/features-complete.json'
    features = read(feature_file)
    if features['status'] != 'FEATURE_REPLAY_BITWISE_ACCEPTED' or len(features['frames']) != 479 or features['cards'] != 16:
        raise ValueError('Expected the same real validated Waymo features')
    torch.set_num_threads(1)
    baseline_file = HEADS / WAYMO_BASE / 'dlc/predicted.json'
    original = read(baseline_file)
    if original['paired_feature_manifest']['sha256'] != digest(feature_file):
        raise ValueError('Changed matched native Waymo original predictions')
    model = Actor(TASK / freeze['arms'][FIRST]['policy']['path'])
    tokens, poses, scores = [], [], []
    for key, row in features['frames'].items():
        path = Path(row['feature']['path'])
        if digest(path) != row['feature']['sha256']:
            raise ValueError(f'Changed real Waymo feature: {key}')
        with np.load(path, allow_pickle=False) as data:
            inputs = [torch.from_numpy(data[k])[None] for k in ('z', 'query', 'aux')]
            p, q = model.parts(*inputs)
        tokens.append(key)
        poses.append(p)
        scores.append(q)
    p, q = np.concatenate(poses), np.concatenate(scores)
    baseline = np.asarray([original['trajectories'][key] for key in tokens], dtype=np.float32)
    if not np.array_equal(apply(p, q, freeze['rule']), baseline):
        raise ValueError('Baseline native Waymo should reproduce bitwise')
    statistics = {}
    for name, definition in freeze['arms'].items():
        actual, geometry = action(p, q, definition['permutation'], freeze['rule'], baseline)
        variant = HEADS / name
        config = variant / 'freeze.json'
        if read(config)['weights']['sha256'] != definition['policy']['sha256']:
            raise ValueError('Different NAVTEST and Waymo model identity')
        def source_binding(path):
            return {'path': str(path), 'sha256': digest(path)}
        predicted = variant / 'dlc/predicted.json'
        unchanged(predicted, {'arm': name, 'freeze': source_binding(config),
                             'paired_feature_manifest': source_binding(feature_file),
                             'trajectories': dict(zip(tokens, actual.tolist(), strict=True))})
        subprocess.run([*shell, 'score', name], cwd=TASK, check=True)
        statistics[name] = {**geometry, 'native': bind(variant / 'dlc/accepted.json'), 'commands': bind(predicted)}
    unchanged(ROOT / 'WOD/geometry.json', {'frozen': bind(ROOT / 'frozen.json'), 'same_causal_features': bind(feature_file),
              'original': bind(HEADS / WAYMO_BASE / 'dlc/accepted.json'), 'geometry': statistics})
    print(statistics, flush=True)


def verify_online():
    freeze = lock()
    model = Actor(TASK / freeze['arms'][FIRST]['policy']['path'])
    torch.set_num_threads(1)
    fixture = PACKAGE / 'example-features.npz'
    with np.load(fixture, allow_pickle=False) as z:
        keys = z['tokens'].astype(str)
        tensors = [torch.from_numpy(z[k]) for k in ('z', 'query', 'aux')]
    exact = ROOT / 'NAVTEST' / (FIRST + '.json')
    official = read(exact)
    audited = read(exact.with_name('exports.json'))['models'][FIRST]
    if audited['predictions'] != bind(exact) or not audited['same_count_every_row']:
        raise ValueError('The first preselected actor lost the full physical readout signature')
    expect = np.asarray([official[k] for k in keys], dtype=np.float32)
    result = model(*tensors).numpy()
    gap = float(np.abs(result - expect).max())
    if gap > 1e-5 or result.shape != (len(keys), 8, 3):
        raise ValueError('Actual online control differs from the first predeclared offline model')
    accepted = {'checkpoint': freeze['arms'][FIRST]['policy']['sha256'], 'actor': bind(ACTOR)['sha256'],
                'actual_fixture': bind(fixture), 'sequences': len(keys), 'max_tensor_diff': gap, 'forecast': bind(exact),
                'policy_selection': 'first of three registered seeds, independent of benchmark results'}
    unchanged(ROOT / 'online-parity.json', accepted)
    print(accepted, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('lock', 'export', 'v1', 'v2', 'waymo', 'verify'))
    action_name = cli.parse_args().action
    if action_name in ('v1', 'v2'):
        native(action_name)
    else:
        {'lock': lock, 'export': offline, 'waymo': waymo, 'verify': verify_online}[action_name]()
