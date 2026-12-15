"""Measure independent BC paths and replay one predeclared kernel readout if material."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from anchor_explore import ANCHORS, BENCH, ROOT as ORIGINAL, TASK, digest, package, read, source, unchanged, validated_score
from bc_expand import array, atomic_file, bind, mapper
from bc_modes_actor import Actor, distance, readout
from recording_selection import per_scene
from readout import apply


ROOT = TASK / 'runtime/edge-target-explore/bc-reference-modes'
PLAN = TASK / 'research/edge-bc-reference-modes.md'
WOD = TASK / 'runtime/edge-waymo'
REFERENCE = TASK / 'runtime/edge-evening/policies/anchor-bc-mean-joint-a33/policy.json'
NAME = 'bc-kernel-joint-a33'
ORIGINAL_NAME = 'bc-mean-joint-a33'
TAGS = ANCHORS['bc-mean']
PAIRS = ((0, 1), (0, 2), (1, 2))
ACTOR = Path(__file__).with_name('bc_modes_actor.py')
RULE = {'column': 'joint', 'epsilon': .008, 'alpha': 1 / 3}
QUANTILES = [.1, .5, .75, .9, .95, .99]


def original_config():
    cfg = read(REFERENCE)
    if {k: cfg['rule'][k] for k in RULE} != RULE or len(cfg['reference_weights']) != 3:
        raise ValueError('Use the actual original fixed three-BC policy')
    for reference, tag in zip(cfg['reference_weights'], TAGS, strict=True):
        established = source(tag)
        if reference['path'] != established['weights'] or reference['sha256'] != established['sha256']:
            raise ValueError('Changed independent reference or frozen BC identity')
    return cfg


def discrepancy(seeds):
    tracks = np.stack([np.linalg.norm((seeds[:, i] - seeds[:, j])[..., :2], axis=-1) for i, j in PAIRS], axis=1)
    values = {'case_max_pair_max_point_m': tracks.max(axis=(1, 2)), 'case_max_pair_mean_point_m': tracks.mean(-1).max(-1)}
    return {k: {'quantile_levels': QUANTILES, 'quantiles': np.quantile(v, QUANTILES).tolist(),
                'greater_than': {str(x): int((v > x).sum()) for x in (.25, .5, 1.)}} for k, v in values.items()}


def emitted(proposals, scores, seeds, avg, temperature, hard=False):
    aggregate = {}
    for lo in range(0, len(proposals), 384):
        x = slice(lo, lo + 384)
        result = readout(proposals[x], scores[x], seeds[x], avg[x], temperature, hard)
        for field, part in result.items():
            aggregate.setdefault(field, []).append(part)
    return {k: np.concatenate(v) for k, v in aggregate.items()}


def summarize(pred, baseline, slot, baseline_slot):
    move = np.linalg.norm((pred - baseline)[..., :2], axis=-1)
    spread = move.max(1)
    return {'rows': len(pred), 'changed_candidate_ids': int((slot != baseline_slot).sum()),
            'case_max_route_change_median': float(np.median(spread)),
            'case_mean_route_change_median': float(np.median(move.mean(1))),
            'case_max_route_changes_gt_025m': int((spread > .25).sum()),
            'case_max_route_changes_gt_05m': int((spread > .5).sum()),
            'case_max_route_changes_gt_1m': int((spread > 1).sum())}


def source_calibration():
    source_file = ROOT / 'source-calibration.json'
    policy_file = ROOT / 'policy.json'
    if source_file.is_file():
        receipt = read(source_file)
        if receipt['policy'] != bind(policy_file) or receipt['plan'] != bind(PLAN):
            raise ValueError('Changed prior source calibration')
        return receipt
    from bc_expand import SOURCE, verified_npy
    from anchor_actor import Actor as AvgActor

    original = original_config()
    torch.set_num_threads(2)
    plan = mapper('TRAIN')
    A = verified_npy(SOURCE, read(SOURCE / 'complete.json'), 'fit-rows.npy')
    all_tokens = array('TRAIN', 'token').astype(str)
    recordings = array('TRAIN', 'session').astype(str)
    groups = {}
    for row in A:
        groups.setdefault(recordings[row], []).append(int(row))
    def key(token):
        return sha256(('BC-kernel-271569:' + token).encode()).digest()
    groups = [sorted(groups[log], key=lambda i: key(all_tokens[i])) for log in sorted(groups, key=key)]
    panel = np.asarray([ids[i] for i in range(max(map(len, groups))) for ids in groups if i < len(ids)][:1024])
    if len(panel) != 1024 or len(set(recordings[panel])) != 85:
        raise ValueError('The balanced original A source observation panel is incomplete')
    x = AvgActor(REFERENCE)
    all_aux = array('TRAIN', 'aux')
    all_paths = []
    with torch.inference_mode():
        for lo in range(0, len(panel), 32):
            ids = panel[lo:lo + 32]
            obs = plan.gather(ids)
            obs = x.model.observations(obs['z'], obs['query'], torch.from_numpy(all_aux[ids]))
            candidates, logits = x.model.proposals(*obs)
            seeds = torch.stack([head(*obs) for head in x.references], dim=1)
            avg = x.core.decode(x.core.encode(seeds).mean(1))
            all_paths.append((candidates.numpy(), logits.sigmoid().numpy(), seeds.numpy(), avg.numpy()))
    p, q, s, avg = (np.concatenate([items[j] for items in all_paths]) for j in range(4))
    pairs = np.stack([distance(s[:, i], s[:, j]) for i, j in PAIRS], axis=1)
    tau = float(np.median(pairs))
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError('No source separation between the three learned references')
    unchanged(policy_file, {**original, 'rule': RULE, 'mode': NAME, 'temperature': tau})
    acts = emitted(p, q, s, avg, tau, True)
    baseline = apply(np.concatenate((p, avg[:, None]), axis=1), q, RULE)
    observed = array('TRAIN', 'gt')[panel]
    comparisons = {}
    for name, field in (('kernel', 'plan'), ('source-hard-nearest', 'hard_plan')):
        pred = acts[field]
        slot = 'slot' if name == 'kernel' else 'hard_slot'
        comparisons[name] = summarize(pred, baseline, acts[slot], acts['original_slot'])
        comparisons[name]['ade'] = float(np.linalg.norm((pred - observed)[..., :2], axis=-1).mean())
    receipt = {'rows': len(panel), 'recordings': len(groups), 'temperature': tau, 'plan': bind(PLAN), 'policy': bind(policy_file),
               'source_ids': all_tokens[panel].tolist(), 'causal_cache': plan.plan_sha, 'reference': bind(REFERENCE), 'actor': bind(ACTOR),
               'source_baseline_ade': float(np.linalg.norm((baseline - observed)[..., :2], axis=-1).mean()),
               'comparisons': comparisons, 'disagreement': discrepancy(s)}
    unchanged(source_file, receipt)
    print(tau, comparisons, flush=True)
    return receipt


def export_nav():
    from physical_eval import assets
    fixed = source_calibration()
    home = ROOT / 'NAVTEST'
    torch.set_num_threads(1)
    tokens, positions, _, scores, _ = assets('TEST')
    s, refs = [], {}
    reference_identity = original_config()['reference_weights']
    for tag, identity in zip(TAGS, reference_identity, strict=True):
        file = BENCH / 'exports' / tag / 'official-predictions.json'
        proved = read(file.with_name('official-complete.json'))
        data = read(file)
        if (len(data) != 12146 or set(data) != set(tokens) or proved['official_predictions_sha256'] != digest(file)
                or proved['weights_sha256'] != identity['sha256']):
            raise ValueError('Changed independently logged NAVTEST reference trajectory')
        s.append(np.asarray([data[k] for k in tokens], dtype=np.float32))
        refs[tag] = bind(file)
    seeds = np.stack(s, axis=1)
    core = package().core
    avg = core.decode(core.encode(torch.from_numpy(seeds)).mean(1)).numpy()
    base = ORIGINAL / 'NAVTEST' / (ORIGINAL_NAME + '.json')
    raw = read(base)
    cached = np.asarray([raw[k] for k in tokens], dtype=np.float32)
    proposals = positions[:, :64]
    baseline = apply(np.concatenate((proposals, avg[:, None]), axis=1), scores, RULE)
    if not np.array_equal(baseline, cached):
        raise ValueError('Original averaging and near tie did not replicate the already evaluated NAV commands')
    trial = emitted(proposals, scores, seeds, avg, fixed['temperature'])
    motion = summarize(trial['plan'], baseline, trial['slot'], trial['original_slot'])
    gate = motion['changed_candidate_ids'] >= .05 * len(tokens) and motion['case_max_route_changes_gt_025m'] >= .02 * len(tokens)
    proofs = {}
    if gate:
        pred = home / (NAME + '.json')
        unchanged(pred, dict(zip(tokens.tolist(), trial['plan'].tolist(), strict=True)))
        proofs = {'prediction': bind(pred), 'policy': fixed['policy']}
    checked = {'material_change': bool(gate), 'comparison': motion, 'disagreement': discrepancy(seeds),
               'baseline': bind(base), 'references': refs, 'trial': proofs, 'source': bind(ROOT / 'source-calibration.json')}
    unchanged(home / 'diagnostic.json', checked)
    print({k: checked[k] for k in ('material_change', 'comparison', 'disagreement')}, flush=True)


def waymo():
    fixed = source_calibration()
    feature_file = WOD / 'extensions/dlc/features-complete.json'
    feature = read(feature_file)
    if feature['status'] != 'FEATURE_REPLAY_BITWISE_ACCEPTED' or feature['cards'] != 16 or len(feature['frames']) != 479:
        raise ValueError('Expected the complete certified causal Waymo observation set')
    frozen = WOD / 'extensions/heads/anchor-bc-mean-joint-a33/dlc/predicted.json'
    prior = read(frozen)
    if prior['paired_feature_manifest']['sha256'] != digest(feature_file) or set(prior['trajectories']) != set(feature['frames']):
        raise ValueError('The Waymo averaged reference used a different causal observation')
    torch.set_num_threads(1)
    actor = Actor(ROOT / 'policy.json')
    tokens, positions, conf, independent, averages = [], [], [], [], []
    for token, item in feature['frames'].items():
        path = Path(item['feature']['path'])
        if digest(path) != item['feature']['sha256']:
            raise ValueError(f'Changed Waymo causal feature on frame {token}')
        with np.load(path, allow_pickle=False) as frame:
            z, q = [torch.from_numpy(frame[k]).view(torch.bfloat16)[None] for k in ('z', 'query')]
            p, c, samples, average = actor.paths(z, q, torch.from_numpy(frame['aux'])[None])
        tokens.append(token)
        positions.append(p)
        conf.append(c)
        independent.append(samples)
        averages.append(average)
    p, q, s, a = [np.concatenate(v) for v in (positions, conf, independent, averages)]
    fixed_baseline = apply(np.concatenate((p, a[:, None]), axis=1), q, RULE)
    baseline = np.asarray([prior['trajectories'][token] for token in tokens], dtype=np.float32)
    if not np.array_equal(fixed_baseline, baseline):
        raise ValueError('Unexpected change from existing Waymo predictions')
    out = emitted(p, q, s, a, fixed['temperature'])
    trial = ROOT / 'WOD/causal-commands.npz'
    atomic_file(trial, lambda f: np.savez_compressed(f, tokens=np.asarray(tokens), individual=s, baseline=baseline, candidate=out['plan']))
    receipt = {'frames': len(tokens), 'scenes': len({token.rsplit('-', 1)[0] for token in tokens}),
               'baseline_bitwise': True, 'feature_signature': bind(feature_file), 'policy': fixed['policy'],
               'trajectories': bind(trial), 'disagreement': discrepancy(s),
               'comparison': summarize(out['plan'], baseline, out['slot'], out['original_slot'])}
    unchanged(ROOT / 'WOD/diagnostic.json', receipt)
    print({k: receipt[k] for k in ('frames', 'comparison', 'disagreement')}, flush=True)


def native(version):
    home = ROOT / 'NAVTEST'
    findings = read(home / 'diagnostic.json')
    if not findings['material_change']:
        print('Native replay skipped by the registered physical change threshold', flush=True)
        return
    pred = home / (NAME + '.json')
    if findings['trial']['prediction'] != bind(pred):
        raise ValueError('Changed signed NAVTEST action')
    out = home / version
    if not out.exists():
        with TemporaryDirectory(dir=home) as folder:
            tmp = Path(folder) / version
            args = [sys.executable, '-Bu', 'src/score_policies.py', '--protocol', version, '--split', 'TEST',
                    '--workers', '10', '--verify-scenes', '16', '--predictions', f'{NAME}={pred}', '--output', str(tmp)]
            subprocess.run(args, cwd=TASK, check=True, env={**os.environ, 'OMP_NUM_THREADS': '1',
                           'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
            tmp.rename(out)
    receipt = out / 'complete.json'
    result = validated_score(receipt, NAME, digest(pred), version)
    original = ORIGINAL / 'NAVTEST' / version
    base = per_scene(original, read(original / 'complete.json'), ORIGINAL_NAME)
    changed = per_scene(out, read(receipt), NAME)
    if not base.index.equals(changed.index):
        raise ValueError('A paired action went to a different native observation')
    groups, ind, sizes = np.unique(base.log_name.str.rsplit('_', n=2).str[0], return_inverse=True, return_counts=True)
    if len(groups) != 44:
        raise ValueError('Incomplete native comparison recordings')
    values = 100 * (changed.score.to_numpy() - base.score.to_numpy())
    draws = np.random.default_rng(271570).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
    sample = (draws @ np.bincount(ind, weights=values)) / (draws @ sizes)
    result.update({'difference': float(values.mean()), 'ci95': np.quantile(sample, [.025, .975]).tolist(),
                   'eligible': result['value'] >= (94 if version == 'v1' else 92), 'policy': findings['trial']['policy']})
    unchanged(home / f'{version}-accepted.json', result)
    print(version, result, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('source', 'nav', 'waymo', 'v1', 'v2'))
    phase = cli.parse_args().action
    if phase in ('v1', 'v2'):
        native(phase)
    else:
        {'source': source_calibration, 'nav': export_nav, 'waymo': waymo}[phase]()
