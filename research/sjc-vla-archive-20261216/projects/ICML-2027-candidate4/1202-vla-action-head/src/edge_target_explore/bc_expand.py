"""Continue the same matched BC seeds with pooled demonstrations or an equal-budget A replay."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from anchor_explore import BASE, TASK, TRAINS, digest, read, source, unchanged

sys.path.insert(0, str(TASK / 'src/edge_full_controls'))
from features import MappedFeatures, verified_npy
from source import FEATURE_ROOT, plan_root

sys.path.insert(0, str(TASK / 'src/edge_student'))
from train import BATCH, DECAY, atomic_file, seeded_head, step
from local_tune import OBS as TUNE_FEATURES, PLAN as TUNE_PLAN, identities


ROOT = TASK / 'runtime/edge-target-explore/bc-expansion'
CONTRACT = TASK / 'research/edge-bc-source-expansion.md'
DATA = TASK / 'runtime/corpus-raw'
SOURCE = BASE / 'source-v1'
READY = FEATURE_ROOT / 'sft-g2-formal/train-ready.json'
BC = (270991, 270992, 270993)
SIZES = (72075, 6843, 6895, 17475)
AMEND = {'column': 'joint', 'epsilon': .008, 'alpha': 1 / 3}
PORTIONS = ('replay-A', 'expanded')
LR = .000032


def array(split, field):
    return np.load(DATA / split / (field + '.npy'), mmap_mode='r', allow_pickle=False)


def bind(file):
    return {'path': str(file.relative_to(TASK)), 'sha256': digest(file)}


def prepare():
    raw = read(SOURCE / 'complete.json')
    ready = read(READY)
    backbone = 'sft-g2'
    known = plan_root(backbone) / 'plan.json'
    if (raw['plans'][backbone]['sha256'] != digest(known) or ready['count'] != sum(SIZES[:3])
            or ready['plan_sha256'] != digest(known) or ready['status'] != 'accepted'):
        raise ValueError('Expected the complete frozen causal source TRAIN features')
    if read(TUNE_PLAN)['checkpoint'] != read(known)['checkpoint']:
        raise ValueError('Pooled TRAIN and TUNE must share the identical causal backbone')
    features, coordinate_tune, tune, tune_index = identities()
    members = [verified_npy(SOURCE, raw, f'{r}-rows.npy') for r in ('fit', 'design', 'confirm')]
    sessions = array('TRAIN', 'session').astype(str)
    tokens = array('TRAIN', 'token').astype(str)
    counts = [(len(rows), len(set(sessions[rows]))) for rows in members]
    counts.append((len(tune), len(set(array('TUNE', 'session').astype(str)))))
    if counts != [(72075, 85), (6843, 22), (6895, 23), (17475, 32)]:
        raise ValueError('The declared source recordings or counts changed')
    if (len(set(tokens) | set(tune)) != sum(SIZES) or len(set(sessions) | set(array('TUNE', 'session').astype(str))) != 162
            or not np.array_equal(array('TRAIN', 'gt')[members[0]], verified_npy(SOURCE, raw, 'gt.npy'))):
        raise ValueError('Source deduplication or exact original A demonstration parity failed')
    pools = {'tokens': set(tokens) | set(tune), 'recordings': set(sessions) | set(array('TUNE', 'session').astype(str))}
    external = TASK / 'runtime/edge-external/navsafe/freeze.json'
    navsafe = read(external)['rows']
    held = {'NAVTEST': (set(array('TEST', 'token').astype(str)), set(array('TEST', 'session').astype(str))),
            'NavSafe': ({r['token'] for r in navsafe}, {r['source_recording'] for r in navsafe})}
    native = TASK / 'runtime/edge-local-consensus/control-audit/official/NAVHARD/native-navhard'
    hard = native / 'same-epsilon-ungated/per-scene.csv.gz'
    evidence = read(native / 'complete.json')
    if (evidence['scenes'], evidence['groups'], evidence['models']['same-epsilon-ungated']['files_sha256'][hard.name]) != (5912, 225, digest(hard)):
        raise ValueError('The full-width NavHard source IDs lack their original acceptance')
    with gzip.open(hard, 'rt', newline='') as f:
        scenes = list(csv.DictReader(f))
    held['NavHard'] = ({r['token'] for r in scenes}, {r['log_name'].rsplit('_', 2)[0] for r in scenes})
    leakage = {benchmark: {'tokens': len(keys), 'recordings': len(logs), 'token_overlap': len(pools['tokens'] & keys),
                           'recording_overlap': len(pools['recordings'] & logs)} for benchmark, (keys, logs) in held.items()}
    if any(v['token_overlap'] or v['recording_overlap'] for v in leakage.values()):
        raise ValueError(f'The continuation data overlap held target recordings: {leakage}')
    for split in ('TRAIN', 'TUNE'):
        gt = array(split, 'gt')
        if gt.shape != (len(array(split, 'token')), 8, 3) or not np.isfinite(gt).all():
            raise ValueError('Missing real recorded human demonstrations')
    ROOT.mkdir(exist_ok=True, parents=True)
    coords = ROOT / 'tune-positions.npy'
    if coords.is_file():
        if not np.array_equal(np.load(coords, allow_pickle=False), coordinate_tune):
            raise ValueError('TUNE observed feature binding changed')
    else:
        atomic_file(coords, lambda f: np.save(f, coordinate_tune, allow_pickle=False))
    targets = {f'{split}_{field}': bind(DATA / split / (field + '.npy'))
               for split in ('TRAIN', 'TUNE') for field in ('token', 'index', 'session', 'gt', 'aux')}
    checkpoints = {str(seed): {'weights': source(f'bc-{seed}'), 'optimizer': bind(TRAINS / f'bc-{seed}/checkpoint.pt')} for seed in BC}
    receipt = {'contract': bind(CONTRACT), 'train_plan': bind(known), 'train_features': bind(READY), 'train_source': bind(SOURCE / 'complete.json'),
               'tune_plan': bind(TUNE_PLAN), 'tune_features': bind(TUNE_FEATURES / 'complete.json'), 'tune_positions': bind(coords),
               'held_navsafe': bind(external), 'held_navhard': bind(hard), 'source_data': targets,
               'parts': {p: list(c) for p, c in zip(('A', 'B', 'C', 'TUNE'), counts, strict=True)},
               'no_target_overlap': leakage, 'seed_initial': checkpoints, 'distinct_expanded': sum(SIZES),
               'same_updates': (sum(SIZES) + BATCH - 1) // BATCH, 'same_batch': BATCH, 'continued_lr': LR}
    unchanged(ROOT / 'source-frozen.json', receipt)
    print(receipt['parts'], leakage, receipt['same_updates'], len(features), len(tune_index), flush=True)


def mapper(split):
    if split == 'TRAIN':
        record = read(SOURCE / 'complete.json')
        ref = record['plans']['sft-g2']
        coord = verified_npy(SOURCE, record, 'sft-g2-rows.npy')
        return MappedFeatures(FEATURE_ROOT / 'sft-g2-formal/TRAIN', ref['chunks'], coord,
                              array(split, 'token'), array(split, 'index'), ref['sha256'])
    if split == 'TUNE':
        pos = np.load(ROOT / 'tune-positions.npy', allow_pickle=False)
        return MappedFeatures(TUNE_FEATURES, read(TUNE_PLAN)['chunks'], pos, array(split, 'token'), array(split, 'index'), digest(TUNE_PLAN))
    cache = BASE / 'benchmark-v1/TEST/sft-g2'
    accept = read(cache / 'input-binding.json')
    item = accept['identity']
    plan = Path(item['plan'])
    pos = cache / 'positions.npy'
    if (item['plan_sha256'], accept['positions_sha256']) != (digest(plan), digest(pos)):
        raise ValueError('Held benchmark features changed')
    return MappedFeatures(item['features'], read(plan)['chunks'], np.load(pos, allow_pickle=False), array('TEST', 'token'),
                          array('TEST', 'index'), item['plan_sha256'])


def initial(seed, device, lockdown):
    match = lockdown['seed_initial'][str(seed)]
    checkpoint = TASK / match['optimizer']['path']
    weights = TASK / match['weights']['weights']
    if digest(checkpoint) != match['optimizer']['sha256'] or digest(weights) != match['weights']['sha256']:
        raise ValueError('The common BC initialization changed')
    old = torch.load(checkpoint, map_location='cpu', weights_only=True)
    reference = torch.load(weights, map_location='cpu', weights_only=True)
    if any(not torch.equal(old['model'][k], v) for k, v in reference.items()):
        raise ValueError('The original optimizer checkpoint does not contain the already validated BC model')
    model = seeded_head('bc', seed, device)
    model.load_state_dict(reference, strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    optimizer.load_state_dict(old['optimizer'])
    for group in optimizer.param_groups:
        group['lr'] = LR
    return model, optimizer


def plan_order(arm, seed, indices):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 271554]))
    a = rng.permutation(indices)
    all_train = sum(SIZES[:3])
    extra = np.concatenate((np.setdiff1d(np.arange(all_train), indices, assume_unique=True),
                            np.arange(all_train, all_train + SIZES[3])))
    position = rng.permutation(sum(SIZES))
    second = rng.permutation(extra) if arm == 'expanded' else rng.permutation(indices)[:len(extra)]
    return np.concatenate((a, second))[position]


def copy_target(path, item):
    if digest(path) != item['sha256']:
        raise ValueError('Changed source target or telemetry')
    return np.array(np.load(path, mmap_mode='r', allow_pickle=False), copy=True)


def train(arm, seed, smoke=False):
    proof = read(ROOT / 'source-frozen.json')
    device = torch.device('cuda:0')
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'PPU-ZW810E':
        raise ValueError('Each genuine continuation lane requires one physical PPU')
    if not smoke and not socket.gethostname().startswith('dlc1y655hnd6ohva-'):
        raise ValueError('Use the selected A-node for formal training')
    torch.set_num_threads(2)
    directory = ROOT / ('smoke' if smoke else 'trained') / arm / str(seed)
    receipt = directory / 'complete.json'
    final = directory / 'weights.pt'
    directory.mkdir(exist_ok=True, parents=True)
    identity = {'arm': arm, 'seed': seed, 'batch': BATCH, 'updates': proof['same_updates'],
                'source': digest(ROOT / 'source-frozen.json'), 'lr': LR, 'smoke': smoke}
    if receipt.is_file():
        result = read(receipt)
        if result['identity'] != identity or result['weights'] != digest(final):
            raise ValueError('Existing formal continuation differs')
        return
    model, opt = initial(seed, device, proof)
    train_m, tune_m = mapper('TRAIN'), mapper('TUNE')
    raw = read(SOURCE / 'complete.json')
    fit = verified_npy(SOURCE, raw, 'fit-rows.npy')
    order = plan_order(arm, seed, fit)
    base_n = sum(SIZES[:3])
    if smoke:
        picked = [int(fit[0]), int(fit[-1])]
        if arm == 'expanded':
            picked.extend([int(verified_npy(SOURCE, raw, k + '-rows.npy')[0]) for k in ('design', 'confirm')])
            picked.extend((base_n, sum(SIZES) - 1))
        else:
            picked.extend(map(int, fit[1:5]))
        order = np.asarray(picked)
    targets = {}
    fields = {'TRAIN': ['aux', 'gt'], 'TUNE': ['aux', 'gt']}
    for split, kind in fields.items():
        targets[split] = {k: copy_target(DATA / split / (k + '.npy'), proof['source_data'][f'{split}_{k}']) for k in kind}
    began = monotonic()
    if smoke:
        band = [order[order < base_n], order[order >= base_n] - base_n]
        groups = [(name, m.gather(ids), ids) for name, m, ids in zip(('TRAIN', 'TUNE'), (train_m, tune_m), band, strict=True) if len(ids)]
        batch = {k: torch.cat([block[k] for _, block, _ in groups]).to(device) for k in ('z', 'query')}
        batch.update({k: torch.from_numpy(np.concatenate([targets[n][k][ids] for n, _, ids in groups])).to(device) for k in ('aux', 'gt')})
        history = [step('bc', model, batch, opt, device)]
        tokens = [str(mapper.tokens[i]) for mapper, ids in zip((train_m, tune_m), band, strict=True) for i in ids]
    else:
        if len(np.unique(order)) != (sum(SIZES) if arm == 'expanded' else SIZES[0]):
            raise ValueError('The paired true exposure schedule changed')
        select = {'TRAIN': np.arange(base_n) if arm == 'expanded' else fit, 'TUNE': np.arange(SIZES[-1])}
        if arm == 'replay-A':
            train_m = MappedFeatures(train_m.root, train_m.chunks, train_m.coordinates[fit], train_m.tokens[fit],
                                     train_m.indices[fit], train_m.plan_sha)
        resident = {'TRAIN': train_m.resident(device)}
        if arm == 'expanded':
            resident['TUNE'] = tune_m.resident(device)
        indices = {}
        offset = 0
        for split, r in resident.items():
            lookup = select[split] + (0 if split == 'TRAIN' else base_n)
            indices[split] = (lookup, offset, r)
            offset += len(lookup)
        rank = np.full(sum(SIZES), -1, dtype=np.int64)
        for lookup, offset, _ in indices.values():
            rank[lookup] = np.arange(offset, offset + len(lookup))
        # Packed causal views already reside on each allocated PPU. Keep the per-corpus buffers separate.
        tensors = {split: {k: torch.from_numpy(targets[split][k][select[split]]).to(device) for k in ('aux', 'gt')}
                   for split in resident}
        cpu_groups = order >= base_n
        points = torch.from_numpy(rank[order]).to(device)
        if np.any(rank[order] < 0):
            raise ValueError('A requested retained source row is missing')
        history, tokens = [], []
        for off in range(0, len(order), BATCH):
            picked = points[off:off+BATCH]
            tune_rows = cpu_groups[off:off+BATCH]
            actual = {}
            for field in ('z', 'query', 'aux', 'gt'):
                shape = (len(picked), 132, 2048) if field == 'z' else (len(picked), 2048) if field == 'query' else (len(picked), 24) if field == 'aux' else (len(picked), 8, 3)
                target = torch.empty(shape, dtype=torch.bfloat16 if field in ('z', 'query') else torch.float32, device=device)
                for split, (_, offset, r) in indices.items():
                    selected = torch.from_numpy(np.flatnonzero(tune_rows if split == 'TUNE' else ~tune_rows)).to(device)
                    ids = picked[selected] - offset
                    source_array = r[field][r['storage_order'][ids]] if field in ('z', 'query') else tensors[split][field][ids]
                    target[selected] = source_array
                actual[field] = target
            history.append(step('bc', model, actual, opt, device))
        if len(history) != proof['same_updates']:
            raise ValueError('Paired update budget changed')
    atomic_file(final, lambda f: torch.save(model.state_dict(), f))
    outcome = {'identity': identity, 'weights': digest(final), 'updates_actual': len(history), 'source_rows_seen': len(order),
               'mean_loss': float(np.mean([h[0] for h in history])), 'mean_gradient': float(np.mean([h[1] for h in history])),
               'actual_smoke_tokens': tokens, 'seconds': monotonic() - began, 'peak_ppu_bytes': torch.cuda.max_memory_allocated(device)}
    unchanged(receipt, outcome)
    print(outcome, flush=True)


def target(arm, seed):
    torch.set_num_threads(2)
    device = torch.device('cuda:0')
    folder = ROOT / 'trained' / arm / str(seed)
    d = read(folder / 'complete.json')
    checkpoint = folder / 'weights.pt'
    if d['weights'] != digest(checkpoint) or d['identity']['smoke'] or d['updates_actual'] != 3228:
        raise ValueError('Missing matched formal continuation checkpoint')
    model = seeded_head('bc', seed, device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'), strict=True)
    observations = mapper('TEST')
    aux = array('TEST', 'aux')
    output = np.empty((len(aux), 8, 3), np.float32)
    with torch.inference_mode():
        for block in range(len(observations.chunks)):
            ids = np.flatnonzero(observations.coordinates[:, 0] == block)
            for start in range(0, len(ids), 96):
                selected = ids[start:start + 96]
                p = observations.gather(selected)
                plan = model(p['z'].to(device), p['query'].to(device), torch.from_numpy(aux[selected]).to(device))
                output[selected] = plan.cpu().numpy()
    if not np.isfinite(output).all() or output.shape != (12146, 8, 3):
        raise ValueError('Incomplete genuine NAVTEST trajectory readout')
    prediction = folder / 'NAVTEST.npy'
    atomic_file(prediction, lambda f: np.save(f, output, allow_pickle=False))
    unchanged(folder / 'NAVTEST.json', {'observations': observations.plan_sha, 'weights': digest(checkpoint),
                                        'predictions': digest(prediction), 'rows': len(output)})


def schedule():
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(devices) != 16 or len(set(devices)) != 16 or torch.cuda.device_count() != 16:
        raise ValueError('Formal continuation requires a registered 16-card node allocation')
    runs = [(arm, seed) for arm in PORTIONS for seed in BC]
    with ThreadPoolExecutor(len(runs)) as workers:
        def lane(args):
            card, (arm, seed) = args
            p = ROOT / 'trained' / arm / str(seed)
            p.mkdir(exist_ok=True, parents=True)
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': card, 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '2'}
            with (p / 'formal.log').open('a') as log:
                for stage in ('train', 'target'):
                    subprocess.run([sys.executable, '-Bu', __file__, stage, '--arm', arm, '--seed', str(seed)],
                                   cwd=TASK, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            return f'{arm}/{seed}'

        finished = list(workers.map(lane, zip(devices[:len(runs)], runs, strict=True)))
    finals = {f: {'train': bind(ROOT / 'trained' / f / 'complete.json'), 'NAVTEST': bind(ROOT / 'trained' / f / 'NAVTEST.json')} for f in finished}
    unchanged(ROOT / 'trained/complete.json', {'rows': 103288, 'gpu_lanes': len(runs), 'physical_allocation': 16, 'arms': finals})
    print(finished, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('prepare', 'train', 'target', 'launch'))
    cli.add_argument('--arm', choices=PORTIONS)
    cli.add_argument('--seed', type=int, choices=BC)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    if args.action == 'train':
        train(args.arm, args.seed, args.smoke)
    elif args.action == 'target':
        target(args.arm, args.seed)
    else:
        {'prepare': prepare, 'launch': schedule}[args.action]()
