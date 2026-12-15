"""Continue the same three expanded BC models with matched paired replacements."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import socket
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from bc_expand import BC, DECAY, copy_target, initial, mapper, seeded_head, step
from bc_offset_data import (BATCH, EXPANSION, GROUPS, LR, ORDINARY_BATCH, PAIR_BATCH, PAIR_COUNT, ROOT,
                            TASK, UPDATES, array, atomic_file, bind, digest, read, unchanged)


def registered_input():
    path = ROOT / 'source-accepted.json'
    accepted = read(path)
    for key in ('contract', 'original_pooled_source', 'ordinary_indices', 'pair_roster', 'capture'):
        item = accepted[key]
        if digest(TASK / item['path']) != item['sha256']:
            raise ValueError(f'The registered input changed: {key}')
    return accepted


def expanded_weights(seed):
    item = read(EXPANSION / 'trained/complete.json')['arms'][f'expanded/{seed}']
    train_receipt = TASK / item['train']['path']
    trained = read(train_receipt)
    source = read(EXPANSION / 'source-frozen.json')
    checkpoint = train_receipt.with_name('weights.pt')
    if (item['train'] != bind(train_receipt) or trained['weights'] != digest(checkpoint)
            or trained['updates_actual'] != source['same_updates'] or trained['source_rows_seen'] != 103288
            or trained['identity']['seed'] != seed or trained['identity']['arm'] != 'expanded'
            or trained['identity']['smoke']):
        raise ValueError('This checkpoint is not the completed expanded one for the matched seed')
    return checkpoint


def population(split, indices, device):
    observations = mapper(split)
    selected = type(observations)(observations.root, observations.chunks, observations.coordinates[indices],
                                  observations.tokens[indices], observations.indices[indices], observations.plan_sha)
    if len(indices) > BATCH:
        loaded = selected.resident(device)
        storage_order = loaded.pop('storage_order')
    else:
        loaded = {k: v.to(device) for k, v in selected.gather(np.arange(len(indices))).items()}
        storage_order = torch.arange(len(indices), device=device)
    targets = read(EXPANSION / 'source-frozen.json')['source_data']
    for name in ('aux', 'gt'):
        full = copy_target(TASK / targets[f'{split}_{name}']['path'], targets[f'{split}_{name}'])
        ordered = torch.from_numpy(full[indices]).to(device)
        loaded[name] = torch.empty_like(ordered).index_copy_(0, storage_order, ordered)
    loaded.pop('feature_bytes', None)
    return loaded, storage_order


def paired(registered, arm, indices, device):
    group = GROUPS.index(arm)
    data = {}
    for key in ('z', 'q', 'aux', 'gt'):
        item = registered['pair_capture_data'][key]
        selected = np.load(TASK / item['path'], mmap_mode='r', allow_pickle=False)
        view = torch.from_numpy(np.ascontiguousarray(selected[indices, group]))
        if key in ('z', 'q'):
            view = view.view(torch.bfloat16)
        data['query' if key == 'q' else key] = view.to(device)
    return data


def train(arm, seed, smoke=False):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'PPU-ZW810E':
        raise ValueError('Each training lane must have one physical PPU')
    if not smoke and not socket.gethostname().startswith('dlc1y655hnd6ohva-'):
        raise ValueError('Use the assigned A node for the matched paired continuation')
    torch.set_num_threads(2)
    device = torch.device('cuda:0')
    registration = registered_input()
    receipts = ROOT / ('smoke' if smoke else 'trained') / arm / str(seed)
    result = receipts / 'complete.json'
    final = receipts / 'weights.pt'
    receipts.mkdir(exist_ok=True, parents=True)
    if smoke:
        model, _ = initial(seed, device, read(EXPANSION / 'source-frozen.json'))
        initialization = {'purpose': 'DSW engineering only, before expanded weights'}
    else:
        checkpoint = expanded_weights(seed)
        model = seeded_head('bc', seed, device)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        initialization = bind(checkpoint)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    ordinary = np.load(TASK / registration['ordinary_indices']['path'], allow_pickle=False)
    ntrain = len(array('TRAIN', 'aux'))
    rng = np.random.default_rng(np.random.SeedSequence([271565, seed]))
    pair_order = rng.permutation(PAIR_COUNT).reshape(UPDATES, PAIR_BATCH)
    ordinary_order = rng.permutation(ordinary).reshape(UPDATES, ORDINARY_BATCH)
    row_slots = np.argsort(rng.random((UPDATES, BATCH)), axis=1)
    if smoke:
        pair_order = pair_order[:1]
        combined = ordinary_order[0].copy()
        combined[0] = ordinary[ordinary < ntrain][0]
        combined[1] = ordinary[ordinary >= ntrain][0]
        if len(set(combined)) != ORDINARY_BATCH:
            combined = np.concatenate((ordinary[ordinary < ntrain][:14], ordinary[ordinary >= ntrain][:14]))
        ordinary_order = combined.reshape(1, -1)
        row_slots = row_slots[:1]
    digest_order = hashlib.sha256()
    for member in (ordinary_order, pair_order, row_slots):
        digest_order.update(member.astype('<i8', copy=False).tobytes())
    identity = {'arm': arm, 'seed': seed, 'size': BATCH, 'source': bind(ROOT / 'source-accepted.json'),
                'order_sha256': digest_order.hexdigest(), 'initialization': initialization, 'lr': LR, 'smoke': smoke}
    if result.is_file():
        existing = read(result)
        if existing['identity'] != identity or existing['weights'] != digest(final):
            raise ValueError('A previous continuation has a different source or configuration')
        return
    began = monotonic()
    normal_indices = np.sort(ordinary_order.ravel())
    sources = {}
    normal_numbers = {}
    for split, match, delta in (('TRAIN', normal_indices < ntrain, 0), ('TUNE', normal_indices >= ntrain, ntrain)):
        rows = normal_indices[match]
        sources[split], normal_numbers[split] = population(split, rows - delta, device)
    pair_indices = np.sort(pair_order.ravel())
    sources['paired'] = paired(registration, arm, pair_indices, device)
    stash = {k: torch.empty_like(next(iter(sources.values()))[k][:1]).expand(BATCH, *v.shape[1:]).clone()
             for k, v in next(iter(sources.values())).items()}
    history = []
    for extra, plain, shuffle in zip(pair_order, ordinary_order, row_slots, strict=True):
        train_mask = plain < ntrain
        active = {}
        for split, mask in (('TRAIN', train_mask), ('TUNE', ~train_mask)):
            present = torch.from_numpy(np.flatnonzero(mask)).to(device)
            start = 0 if split == 'TRAIN' else np.searchsorted(normal_indices, ntrain)
            coordinates = np.searchsorted(normal_indices, plain[mask]) - start
            active[split] = (present, normal_numbers[split][torch.from_numpy(coordinates).to(device)])
        active['paired'] = (torch.arange(ORDINARY_BATCH, BATCH, device=device),
                            torch.from_numpy(np.searchsorted(pair_indices, extra)).to(device))
        for role, (dest, indices) in active.items():
            for name in stash:
                stash[name][dest] = sources[role][name][indices]
        sh = torch.from_numpy(shuffle).to(device)
        history.append(step('bc', model, {k: v[sh] for k, v in stash.items()}, optimizer, device))
    atomic_file(final, lambda f: torch.save(model.state_dict(), f))
    outcome = {'identity': identity, 'weights': digest(final), 'updates_actual': len(history),
               'ordinary_rows': int(ordinary_order.size), 'paired_rows': int(pair_order.size),
               'averaged_loss': float(np.mean([stat[0] for stat in history])),
               'averaged_gradient': float(np.mean([stat[1] for stat in history])), 'seconds': monotonic() - began,
               'peak_bytes': torch.cuda.max_memory_allocated(device)}
    unchanged(result, outcome)
    print(outcome, flush=True)


def forecast(arm, seed):
    torch.set_num_threads(2)
    folder = ROOT / 'trained' / arm / str(seed)
    receipt = read(folder / 'complete.json')
    cached = folder / 'weights.pt'
    if (receipt['weights'] != digest(cached) or receipt['identity']['smoke']
            or receipt['updates_actual'] != UPDATES or receipt['ordinary_rows'] != UPDATES * ORDINARY_BATCH
            or receipt['paired_rows'] != PAIR_COUNT):
        raise ValueError('The registered short paired continuation is incomplete')
    device = torch.device('cuda:0')
    model = seeded_head('bc', seed, device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(cached, map_location='cpu', weights_only=True), strict=True)
    observations = mapper('TEST')
    history = array('TEST', 'aux')
    predicted = np.empty((len(history), 8, 3), np.float32)
    with torch.inference_mode():
        for i in range(len(observations.chunks)):
            same = np.flatnonzero(observations.coordinates[:, 0] == i)
            for lo in range(0, len(same), 96):
                rows = same[lo:lo + 96]
                data = observations.gather(rows)
                result = model(data['z'].to(device), data['query'].to(device), torch.from_numpy(history[rows]).to(device))
                predicted[rows] = result.cpu().numpy()
    if predicted.shape != (12146, 8, 3) or not np.isfinite(predicted).all():
        raise ValueError('Incomplete true causal held inference')
    file = folder / 'NAVTEST.npy'
    atomic_file(file, lambda f: np.save(f, predicted, allow_pickle=False))
    unchanged(folder / 'NAVTEST.json', {'observations': observations.plan_sha, 'weights': receipt['weights'],
                                      'predictions': bind(file), 'rows': len(predicted)})


def launch():
    cards = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(cards) != 16 or len(set(cards)) != 16 or torch.cuda.device_count() != 16:
        raise ValueError('Formal matched training is scheduled on the assigned 16 physical devices')
    registered = registered_input()
    for key, item in registered['pair_capture_data'].items():
        if digest(TASK / item['path']) != item['sha256']:
            raise ValueError(f'Changed frozen paired training input: {key}')
    arms = [(arm, seed) for arm in GROUPS for seed in BC]
    def lane(item):
        card, (arm, seed) = item
        folder = ROOT / 'trained' / arm / str(seed)
        folder.mkdir(exist_ok=True, parents=True)
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': card, 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1'}
        with (folder / 'formal.log').open('a') as log:
            for phase in ('train', 'forecast'):
                subprocess.run([sys.executable, '-Bu', __file__, phase, arm, str(seed)],
                               cwd=TASK, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        return f'{arm}/{seed}', {'train': bind(folder / 'complete.json'), 'forecast': bind(folder / 'NAVTEST.json')}
    with ThreadPoolExecutor(len(arms)) as workers:
        finished = dict(workers.map(lane, zip(cards[:len(arms)], arms, strict=True)))
    for seed in BC:
        one, other = [read(TASK / finished[f'{arm}/{seed}']['train']['path'])['identity'] for arm in GROUPS]
        if any(one[k] != other[k] for k in one if k != 'arm'):
            raise ValueError('Paired initialization, budgets and sample ordering diverged')
    unchanged(ROOT / 'trained/complete.json', {'arms': finished, 'allocation': 16, 'active_lanes': len(arms),
              'source': bind(ROOT / 'source-accepted.json')})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('train', 'forecast', 'launch'))
    cli.add_argument('arm', choices=GROUPS, nargs='?')
    cli.add_argument('seed', type=int, choices=BC, nargs='?')
    cli.add_argument('--smoke', action='store_true')
    a = cli.parse_args()
    if a.action == 'launch':
        launch()
    elif a.action == 'forecast':
        forecast(a.arm, a.seed)
    else:
        train(a.arm, a.seed, a.smoke)
