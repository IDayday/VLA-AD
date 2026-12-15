"""Train equal-exposure G2 reference heads with a fixed three-teacher TRAIN roster."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np

from gtrs_teacher_compare import cached_drivor, infer_drivor, load_drivor
from gtrs_teacher_source import G2, OFFSETS, OUT, TASK, digest, frame, infer, load_teacher, read, utc, verify, write

FORMAL = OUT / 'matched-students'
DESIGN = TASK / 'research/edge-external-gtrs-source.md'
FROZEN = FORMAL / 'training-roster.json'
SOURCE = OFFSETS / 'captures/fit'
INIT = TASK / 'runtime/edge-full-controls/trained-v1/sft-g2/drivor-v1-270991/weights.pt'
DEVKIT_PYTHON = '/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python'
ARMS = ('gtrs', 'drivor', 'g2')
SEED = 271221


def lock_training():
    FORMAL.mkdir(exist_ok=True)
    if FROZEN.is_file():
        raise FileExistsError(FROZEN)
    verify(G2 / 'source-roster.json', read(G2 / 'roster-verified.json')['roster'])
    verify(OFFSETS / 'rosters/fit.json', read(SOURCE / 'complete.json')['roster'])
    real = sorted(read(G2 / 'source-roster.json'), key=lambda row: row['token'])
    pairs = read(OFFSETS / 'rosters/fit.json')
    if len(real) != 5120 or len(pairs) != 2048 or any(row['role'] != 'fit' for row in pairs):
        raise ValueError('Training inputs must match the existing source feature captures')
    missing = []
    offsets = []
    for i, pair in enumerate(pairs):
        row = pair['moved']
        image = frame(row)['cams'].get('CAM_B0')
        if not image or not (Path(row['sensor_root']) / image['data_path']).is_file():
            missing.append(row['token'])
            continue
        offsets.append({**row, 'offset_feature_index': i})
    stamps = {'real': digest(G2 / 'source-roster.json'), 'offsets': digest(OFFSETS / 'rosters/fit.json'),
              'initial': digest(INIT), 'g2_features': digest(G2 / 'features/complete.json'),
              'offset_features': digest(SOURCE / 'complete.json'), 'registered': digest(DESIGN),
              'pilot': digest(OUT / 'comparison.json')}
    verify(INIT, read(INIT.with_name('complete.json'))['weights_sha256'])
    write(FROZEN, {'frozen_utc': utc(), 'split': 'TRAIN', 'stamps': stamps, 'real': real, 'moved': offsets,
                   'excluded_missing_drivor_B0': missing, 'seed': SEED, 'batch': 64, 'epochs': 12, 'controls': ARMS,
                   'trajectory_loss': {'recorded': .2, 'teacher': .8}, 'source': 'Existing matched real and fit offset captures only'})


def plans_path(teacher, rank, small=False):
    return FORMAL / ('smoke' if small else 'labels') / f'{teacher}-{rank:02}.npz'


def atomic_array(path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pending')
    with tmp.open('wb') as f:
        np.savez(f, **kwargs)
    tmp.replace(path)


def label(teacher, rank, small):
    import torch

    torch.set_num_threads(2)
    panel = read(FROZEN)
    device = 'cuda'
    ordered = panel['moved'] if teacher == 'drivor' else panel['real'] + panel['moved']
    if small:
        ordered = (panel['real'][:2] + panel['moved'][:2]) if teacher == 'gtrs' else ordered[:2]
    else:
        ordered = sorted(ordered, key=lambda r: (r['raw_path'], r['frame_index']))[rank::16]
    output = plans_path(teacher, rank, small)
    receipt = output.with_suffix('.json')
    if receipt.is_file():
        proof = read(receipt)
        verify(FROZEN, proof['roster'])
        verify(output, proof['poses'])
        with np.load(output, allow_pickle=False) as old:
            if old['tokens'].tolist() != [r['token'] for r in ordered]:
                raise ValueError('Training worker resume order changed')
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Each formal worker is bound to one visible PPU')
    if teacher == 'gtrs':
        model, menu, identity = load_teacher(device)
        samples = [infer(row, model, menu, device)[0][4::5] for row in ordered]
    else:
        expert = load_drivor(device)
        identity = expert['identity']
        samples = [infer_drivor(row, expert, device) for row in ordered]
    atomic_array(output, tokens=[r['token'] for r in ordered], poses=np.stack(samples))
    write(receipt, {'roster': digest(FROZEN), 'rows': len(ordered), 'poses': digest(output), 'identity': identity,
                    'completed_utc': utc()})


def gather(teacher, rows):
    targets = {}
    for rank in range(16):
        path = plans_path(teacher, rank)
        proof = read(path.with_suffix('.json'))
        verify(FROZEN, proof['roster'])
        verify(path, proof['poses'])
        with np.load(path, allow_pickle=False) as db:
            for token, poses in zip(db['tokens'].tolist(), db['poses'], strict=True):
                if token in targets:
                    raise ValueError(f'Duplicate {teacher} training row {token}')
                targets[token] = poses
    tokens = [r['token'] for r in rows]
    if set(tokens) != set(targets):
        raise ValueError(f'Incomplete {teacher} training labels')
    return np.stack([targets[token] for token in tokens])


def assemble():
    panel = read(FROZEN)
    real, moved = panel['real'], panel['moved']
    offsets = [r['offset_feature_index'] for r in moved]
    tokens = [r['token'] for r in real]
    physical = G2 / 'capture/commands.npz'
    verify(physical, read(G2 / 'capture/complete.json')['commands'])
    with np.load(physical, allow_pickle=False) as db:
        ix = {key: i for i, key in enumerate(db['tokens'])}
        base = db['poses'][[ix[key] for key in tokens], 0]
    verify(G2 / 'features/complete.json', panel['stamps']['g2_features'])
    verify(SOURCE / 'complete.json', panel['stamps']['offset_features'])
    g2_proof = read(G2 / 'features/complete.json')
    offset_proof = read(SOURCE / 'complete.json')
    verify(G2 / 'features/state.npz', g2_proof['state_sha'])
    for key in ('z', 'query'):
        verify(G2 / f'features/{key}.npy', g2_proof['files'][key])
    for key in ('z', 'q', 'aux', 'gt', 'expert'):
        verify(SOURCE / (key + '.npy'), offset_proof['files'][key])
    g2_moved = np.load(SOURCE / 'expert.npy', allow_pickle=False, mmap_mode='r')[offsets, 1]
    with np.load(G2 / 'features/state.npz', allow_pickle=False) as feat:
        if feat['tokens'].tolist() != tokens:
            raise ValueError('G2 TRAIN feature order changed')
        gt = np.concatenate((feat['gt'], np.load(SOURCE / 'gt.npy', allow_pickle=False, mmap_mode='r')[offsets, 1]))
        aux = np.concatenate((feat['aux'], np.load(SOURCE / 'aux.npy', allow_pickle=False, mmap_mode='r')[offsets, 1]))
    targets = {
        'gtrs': gather('gtrs', real + moved), 'drivor': np.concatenate((cached_drivor(real), gather('drivor', moved))),
        'g2': np.concatenate((base, g2_moved)),
    }
    if any(value.shape != (len(real) + len(moved), 8, 3) or not np.isfinite(value).all() for value in targets.values()):
        raise ValueError('Unusable matched training target')
    path = FORMAL / 'targets.npz'
    atomic_array(path, tokens=tokens + [r['token'] for r in moved], gt=gt, aux=aux, **targets)
    write(FORMAL / 'targets.json', {'roster': digest(FROZEN), 'targets': digest(path), 'matched_real': len(real),
          'matched_moved': len(moved), 'exposure': len(real) + len(moved)})


def fit(arm, small=False):
    import torch

    sys.path[:0] = [str(TASK / 'src'), str(TASK / 'src/edge_proposals')]
    from direct_actor import trajectory_loss
    from edge_student.model import TrajectoryHead

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    if torch.cuda.device_count() != 1:
        raise ValueError('One visible PPU is required per student')
    panel = read(FROZEN)
    offset_ix = [r['offset_feature_index'] for r in panel['moved']]
    if small:
        out = FORMAL / 'smoke'
        rows = [0, 1, len(panel['real']), len(panel['real']) + 1]
        offset_ix = offset_ix[:2]
        with np.load(plans_path('gtrs', 0, True), allow_pickle=False) as sm, np.load(G2 / 'features/state.npz', allow_pickle=False) as real:
            y = sm['poses']
            aux = np.concatenate((real['aux'][:2], np.load(SOURCE / 'aux.npy', mmap_mode='r')[offset_ix, 1]))
            gt = np.concatenate((real['gt'][:2], np.load(SOURCE / 'gt.npy', mmap_mode='r')[offset_ix, 1]))
    else:
        out = FORMAL / 'trained'
        proof = read(FORMAL / 'targets.json')
        verify(FROZEN, proof['roster'])
        verify(FORMAL / 'targets.npz', proof['targets'])
        with np.load(FORMAL / 'targets.npz', allow_pickle=False) as data:
            y, gt, aux = data[arm], data['gt'], data['aux']
        rows = list(range(len(y)))
    verify(INIT, panel['stamps']['initial'])
    model = TrajectoryHead(192).cuda()
    model.load_state_dict(torch.load(INIT, weights_only=True, map_location='cpu'), strict=True)
    model.train()
    real_slice = slice(2) if small else slice(None)
    z = torch.from_numpy(np.concatenate((np.load(G2 / 'features/z.npy', mmap_mode='r')[real_slice],
                  np.load(SOURCE / 'z.npy', mmap_mode='r')[offset_ix, 1]))).view(torch.bfloat16).cuda()
    query = torch.from_numpy(np.concatenate((np.load(G2 / 'features/query.npy', mmap_mode='r')[real_slice],
                      np.load(SOURCE / 'q.npy', mmap_mode='r')[offset_ix, 1]))).view(torch.bfloat16).cuda()
    y, gt, aux = [torch.from_numpy(np.array(a, copy=True)).cuda() for a in (y, gt, aux)]
    n, epochs, bs = len(rows), 1 if small else panel['epochs'], 2 if small else panel['batch']
    opt = torch.optim.AdamW(model.parameters(), lr=.00010, weight_decay=.012)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((n + bs - 1) // bs), eta_min=.000005)
    curve = []
    for ep in range(epochs):
        order = np.random.default_rng(np.random.SeedSequence([SEED, ep])).permutation(n)
        sums = torch.zeros((), device='cuda')
        for st in range(0, n, bs):
            indices = torch.from_numpy(order[st:st+bs]).cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model(z[indices], query[indices], aux[indices]).float()
                loss = .2 * trajectory_loss(pred, gt[indices]) + .8 * trajectory_loss(pred, y[indices])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            sums += loss.detach() * len(indices)
        curve.append(float(sums.item() / n))
        print(arm, ep + 1, curve[-1], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    path = out / (arm + '.pt')
    tmp = path.with_suffix('.pending')
    torch.save(model.cpu().state_dict(), tmp)
    tmp.replace(path)
    write(out / (arm + '.json'), {'arm': arm, 'weights': digest(path), 'rows': n, 'epochs': epochs,
          'architecture': 'TrajectoryHead(192)', 'initial': panel['stamps']['initial'], 'seed': SEED,
          'target_receipt': digest(FORMAL / 'targets.json') if not small else digest(plans_path('gtrs', 0, True)), 'loss': curve})


def cluster():
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(set(devices)) != 16 or not os.environ.get('COMPUTE_POOL_TASK') or socket.gethostname() not in {
        'dlc1y655hnd6ohva-master-0', 'dlch36bkb1sl1c3u-master-0',
    }:
        raise ValueError('Formal teacher training requires the public 16-PPU task')
    cache = OUT / 'cache'
    cache.mkdir(exist_ok=True)

    def launch(action, rank, *argv):
        logs = FORMAL / 'logs'
        logs.mkdir(exist_ok=True)
        with (logs / f'{action}-{rank:02}-{"-".join(argv)}.log').open('a') as handle:
            subprocess.run([DEVKIT_PYTHON, '-Bu', __file__, action, *argv], cwd=TASK, check=True, stdout=handle,
                           stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank],
                           OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', HF_HUB_OFFLINE='1', TORCH_HOME=str(cache), XDG_CACHE_HOME=str(cache)))

    def offline(rank):
        launch('label', rank, 'gtrs', str(rank))
        launch('label', rank, 'drivor', str(rank))

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(offline, range(16)))
        assemble()
        list(pool.map(lambda item: launch('fit', item[0], item[1]), enumerate(ARMS)))
    out = FORMAL / 'trained'
    write(out / 'complete.json', {'host': socket.gethostname(), 'queue_task': os.environ['COMPUTE_POOL_TASK'],
                                'roster': digest(FROZEN), 'targets': digest(FORMAL / 'targets.json'),
                                'arms': {arm: digest(out / (arm + '.json')) for arm in ARMS}, 'finished_utc': utc()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='action', required=True)
    for name in ('plan', 'assemble', 'cluster'):
        subparsers.add_parser(name)
    labels = subparsers.add_parser('label')
    labels.add_argument('teacher', choices=('gtrs', 'drivor'))
    labels.add_argument('rank', type=int, choices=range(16))
    labels.add_argument('--small', action='store_true')
    train = subparsers.add_parser('fit')
    train.add_argument('arm', choices=ARMS)
    train.add_argument('--small', action='store_true')
    args = parser.parse_args()
    if args.action == 'label':
        label(args.teacher, args.rank, args.small)
    elif args.action == 'fit':
        fit(args.arm, args.small)
    else:
        {'plan': lock_training, 'assemble': assemble, 'cluster': cluster}[args.action]()
