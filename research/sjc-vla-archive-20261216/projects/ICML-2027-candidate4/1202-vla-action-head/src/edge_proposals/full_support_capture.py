"""Capture frozen full-FIT G2 action sets and replay their FIT actions in NAVSIM."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from full_fit import CONTRACT, TASK, trained
from full_eval import load_head
from edge_proposals.data import ROOT as PILOT, observation_dir, observations, read, sha, write


ROOT = TASK / 'runtime/edge-full-support'
PANEL = TASK / 'runtime/edge-priority-panel'
FREEZE = ROOT / 'design/freeze.json'
BONE = 'sft-g2'
SEEDS = (271011, 271012)
ROLES = dict(fit=5120, design=1536, confirm=1536)
NAMES = [f'{BONE}.{seed}.{slot}' for seed in SEEDS for slot in range(64)]
FILES = {'actions.npz': 'actions_sha256', 'latent.npy': 'latent_sha256',
         'original-logits.npy': 'logits_sha256'}


def roster(role):
    path = PANEL / (role + '.json')
    evidence = read(PANEL / 'complete.json')
    subjects = read(path)
    if (evidence['sha256'][role] != sha(path) or len(subjects) != ROLES[role]
            or len(set(subjects)) != ROLES[role]):
        raise ValueError(f'The registered {role} token roster changed')
    return subjects


def feature_receipt(role, tokens, *, smoke=False):
    folder = observation_dir(BONE, role)
    path = folder / 'complete.json'
    proof = read(path)
    if (proof['role'] != role or proof['split'] != 'TRAIN' or proof['smoke']
            or proof['rows'] != len(tokens) or proof['roster_sha256'] != sha(PANEL / (role + '.json'))):
        raise ValueError(f'Expected signed causal observations for G2 {role}')
    fields = ('token.npy',) if smoke else ('token.npy', 'z.npy', 'query.npy', 'aux.npy')
    if any(sha(folder / name) != proof['files'][name] for name in fields):
        raise ValueError(f'G2 {role} input has changed')
    if not np.array_equal(np.load(folder / 'token.npy', allow_pickle=False), tokens):
        raise ValueError(f'G2 {role} observation order differs from registered roster')
    return sha(path)


def frozen_head(seed):
    folder = trained(BONE, 'winner', seed)
    receipt = read(folder / 'complete.json')
    identity = receipt['identity']
    if (receipt['status'] != 'FULL_A_WORLD_STUDENT_FROZEN' or identity['backbone'] != BONE
            or identity['method'] != 'winner' or identity['seed'] != seed or identity['rows'] != 72075
            or identity['steps'] != 13524 or identity['contract_sha256'] != sha(CONTRACT)):
        raise ValueError(f'Expected the two frozen full-A G2 winner weights: {folder}')
    model = load_head('winner', folder / 'weights.pt', receipt['weights_sha256'])
    return model, dict(weights_sha256=receipt['weights_sha256'],
                       training_receipt_sha256=sha(folder / 'complete.json'))


@torch.inference_mode()
def forward(model, inputs, count):
    latent, actions, logits = [], [], []

    def save_latent(_layer, args):
        latent.append(args[0].detach().float().cpu().numpy().copy())

    hook = model.value.register_forward_pre_hook(save_latent)
    try:
        for i in range(0, count, 32):
            poses, values = model(*(inputs[key][i:i+32] for key in ('z', 'query', 'aux')))
            actions.append(poses.cpu().numpy())
            logits.append(values.cpu().numpy())
    finally:
        hook.remove()
    output = tuple(np.concatenate(array) for array in (actions, latent, logits))
    for field, array, rest in zip(FILES, output, ((64, 8, 3), (64, 224), (64, 2)), strict=True):
        if array.shape != (count, *rest) or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f'Invalid FP32 frozen array for {field}')
    return output


def capture_path(role, seed):
    return ROOT / role / BONE / f'winner-{seed}'


def verify_capture(path, expected):
    receipt = read(path / 'complete.json')
    if (any(receipt[key] != value for key, value in expected.items())
            or any(sha(path / name) != receipt[key] for name, key in FILES.items())):
        raise ValueError(f'Existing G2 action surface does not bind the frozen inputs: {path}')
    return sha(path / 'complete.json')


def capture(role):
    freeze = None
    if role == 'confirm':
        decision = read(FREEZE)
        if not isinstance(decision, dict) or not decision:
            raise ValueError('CONFIRM requires the frozen full-A G2 DESIGN decision')
        freeze = sha(FREEZE)
    tokens = roster(role)
    feature_sha = feature_receipt(role, tokens)
    inputs = observations(BONE, role, tokens, 'cpu')
    cells = {}
    for seed in SEEDS:
        start = monotonic()
        model, checkpoint = frozen_head(seed)
        path = capture_path(role, seed)
        identity = dict(role=role, bone=BONE, seed=seed, rows=len(tokens), device='cpu',
                        smoke=False, threads=torch.get_num_threads(), contract=sha(CONTRACT), feature_receipt_sha256=feature_sha,
                        roster_sha256=sha(PANEL / (role + '.json')), freeze_sha256=freeze, **checkpoint)
        if not (path / 'complete.json').is_file():
            action, latent, values = forward(model, inputs, len(tokens))
            path.parent.mkdir(exist_ok=True, parents=True)
            with TemporaryDirectory(dir=path.parent, prefix='.capture-') as tmp:
                stage = Path(tmp) / 'frozen'
                stage.mkdir()
                np.savez(stage / 'actions.npz', tokens=np.asarray(tokens), poses=action)
                np.save(stage / 'latent.npy', latent, allow_pickle=False)
                np.save(stage / 'original-logits.npy', values, allow_pickle=False)
                if freeze is not None and sha(FREEZE) != freeze:
                    raise ValueError('DESIGN freeze changed during CONFIRM capture')
                write(stage / 'complete.json', {**identity, 'elapsed_s': monotonic() - start,
                      **{key: sha(stage / name) for name, key in FILES.items()}})
                stage.rename(path)
        cells[f'{BONE}-{seed}'] = verify_capture(path, identity)
        print(role, seed, len(tokens), flush=True)
    write(ROOT / role / 'captures.json', dict(role=role, sha=cells))


def make_menu(folder, tokens, actions):
    path = folder / 'native-commands.npz'
    names = np.broadcast_to(NAMES, (len(tokens), len(NAMES)))
    with TemporaryDirectory(dir=folder, prefix='.menu-') as tmp:
        pending = Path(tmp) / path.name
        np.savez(pending, tokens=np.asarray(tokens), candidate_ids=names, poses=np.concatenate(actions, axis=1))
        pending.replace(path)
    write(folder / 'menu.json', dict(sha256=sha(path), native_actions_per_protocol=len(tokens)*len(names[0]),
                                    capture_sha256=sha(folder / 'captures.json')))


def menu():
    folder = ROOT / 'fit'
    captures = read(folder / 'captures.json')
    tokens = roster('fit')
    proposals = []
    for seed in SEEDS:
        path = capture_path('fit', seed)
        proof = read(path / 'complete.json')
        expected = captures['sha'][f'{BONE}-{seed}']
        if (sha(path / 'complete.json') != expected or proof['actions_sha256'] != sha(path / 'actions.npz')
                or proof['role'] != 'fit' or proof['smoke']):
            raise ValueError('The full-A FIT commands have changed')
        with np.load(path / 'actions.npz', allow_pickle=False) as source:
            if not np.array_equal(source['tokens'], tokens):
                raise ValueError('The frozen action file changes FIT row order')
            proposals.append(source['poses'])
    make_menu(folder, tokens, proposals)


def verify_native(folder, protocol, menu_sha, tokens):
    rec = read(folder / 'complete.json')
    if (rec['protocol'] != protocol or rec['split'] != 'TRAIN' or rec['input_sha256'] != menu_sha
            or rec['scenes'] != len(tokens) or rec['candidates_per_scene'] != len(NAMES)
            or rec['verified'] != len(tokens) or max(rec['max_error_by_metric'].values()) >= 1e-6
            or any(sha(folder / key) != value for key, value in rec['files_sha256'].items())
            or not np.array_equal(np.load(folder / 'tokens.npy', allow_pickle=False), tokens)
            or not np.array_equal(np.load(folder / 'candidate_ids.npy', allow_pickle=False),
                                  np.broadcast_to(NAMES, (len(tokens), len(NAMES))))):
        raise ValueError(f'Incomplete or changed original {protocol} student-action replay')
    return rec


def native(folder, protocol, tokens, workers):
    source = folder / 'native-commands.npz'
    proof = read(folder / 'menu.json')
    menu_sha = sha(source)
    if (proof['sha256'] != menu_sha or proof['capture_sha256'] != sha(folder / 'captures.json')
            or proof['native_actions_per_protocol'] != len(tokens) * len(NAMES)):
        raise ValueError('The declared FIT action bank changed')
    output = folder / ('native-' + protocol)
    if not (output / 'complete.json').is_file():
        with TemporaryDirectory(dir=folder, prefix=f'.native-{protocol}-') as tmp:
            stage = Path(tmp) / 'scored'
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            subprocess.run([sys.executable, '-B', str(TASK / 'src/score_candidates.py'), '--split', 'TRAIN',
                '--protocol', protocol, '--input', str(source), '--output', str(stage),
                '--workers', str(workers), '--batch-size', '64', '--verify-per-scene', '1'],
                cwd=TASK, env=env, check=True)
            verify_native(stage, protocol, menu_sha, tokens)
            stage.rename(output)
    return verify_native(output, protocol, menu_sha, tokens)


def smoke():
    folder = ROOT / 'engineering-dsw'
    folder.mkdir(exist_ok=True, parents=True)
    tokens = roster('fit')
    feature_sha = feature_receipt('fit', tokens, smoke=True)
    inputs = observations(BONE, 'fit', tokens[:32], 'cpu')
    poses, parity, receipts = [], {}, {}
    phase = PILOT / 'pilot-grid' / BONE
    for seed in SEEDS:
        source = ROOT.parent / 'edge-own-support/fit' / BONE / f'winner-{seed}'
        old = read(source / 'complete.json')
        weights = phase / f'winner-{seed}/weights.pt'
        model = load_head('winner', weights, old['weights_sha256'])
        actual = forward(model, inputs, 32)
        repeated = forward(model, inputs, 32)
        if any(not np.array_equal(a, b) for a, b in zip(actual, repeated, strict=True)):
            raise ValueError('One-thread FP32 capture repeated with different bits')
        for name, key in FILES.items():
            if sha(source / name) != old[key]:
                raise ValueError(f'Prior physical pilot reference changed: {name}')
        with np.load(source / 'actions.npz', allow_pickle=False) as commands:
            if not np.array_equal(commands['tokens'][:32], tokens[:32]):
                raise ValueError('The physical pilot comparison token order differs')
            reference = (commands['poses'][:32], *(np.load(source / name, mmap_mode='r')[:32] for name in tuple(FILES)[1:]))
        errors = [float(np.max(np.abs(a-b))) for a, b in zip(actual, reference, strict=True)]
        def chosen(logits):
            probabilities = torch.from_numpy(logits.copy()).sigmoid().numpy()
            return np.column_stack((probabilities.argmax(1), probabilities.mean(-1).argmax(1)))

        if (any(error > threshold for error, threshold in zip(errors, (1e-5, 5e-6, 5e-6), strict=True))
                or not np.array_equal(chosen(actual[2]), chosen(reference[2]))):
            raise ValueError(f'FP32 capture changes physical pilot commands or selections: {seed} {errors}')
        parity[str(seed)] = errors
        poses.append(actual[0][:4])
        receipts[str(seed)] = sha(source / 'complete.json')
    write(folder / 'captures.json', dict(reference_sha256=receipts))
    make_menu(folder, tokens[:4], poses)
    results = {version: native(folder, version, tokens[:4], 2)['max_error_by_metric'] for version in ('v1', 'v2')}
    write(folder / 'complete.json', dict(status='accepted', device='cpu', threads=torch.get_num_threads(),
              physics_cases=4, capture_cases=32, repeated_fp32_bitwise=True, archived_pilot_top1_exact=True,
              native_actions_per_protocol=4*len(NAMES), capture_max_abs=parity, official_parity=results,
              feature_receipt_sha256=feature_sha, source_sha256=sha(Path(__file__)), full_weights_used=False))
    print('Exact physical pilot surface and two native replay gates', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'capture', 'menu', 'v1', 'v2'))
    parser.add_argument('--role', choices=ROLES)
    parser.add_argument('--workers', type=int, default=40)
    options = parser.parse_args()
    torch.set_num_threads(1)
    if options.phase == 'smoke':
        smoke()
    else:
        gate = read(ROOT / 'engineering-dsw/complete.json')
        if gate['status'] != 'accepted' or gate['source_sha256'] != sha(Path(__file__)):
            raise ValueError('This frozen full-support capture needs physical DSW acceptance')
        if options.phase == 'capture':
            if options.role is None:
                parser.error('capture requires a cohort role')
            capture(options.role)
        elif options.phase == 'menu':
            menu()
        else:
            native(ROOT / 'fit', options.phase, roster('fit'), options.workers)
