"""Export the W4S scorer values on the frozen Edge-student FIT action sets."""

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep

import numpy as np

from external_scorer import ExternalScorer, FORMULA, OUT, OWN, REFERENCE, ROSTER, assay, values
from export import CUDA_COUNT, batches, ordered_rows, read, teacher, write_arrays, write_json


JOBS = {'release': 'dlch36bkb1sl1c3u', 'sft-g2': 'dlc1y655hnd6ohva'}
SEEDS = (271011, 271012)
CHUNK = 64
DSW = OUT / 'gate/DSW'


def inputs(bone):
    tokens_expected = read(ROSTER)
    cells = {}
    for seed in SEEDS:
        name = f'winner-{seed}'
        path = OWN / 'fit' / bone / name
        receipt = read(path / 'complete.json')
        data = path / 'actions.npz'
        if teacher.sha(data) != receipt['actions_sha256']:
            raise ValueError(f'Wrong immutable student commands: {path}')
        with np.load(data, allow_pickle=False) as z:
            tokens, poses = z['tokens'].astype(str), z['poses']
        if (len(tokens) != len(tokens_expected) or np.unique(tokens).size != len(tokens_expected)
                or set(tokens) != set(tokens_expected) or poses.shape != (len(tokens), 64, 8, 3)
                or not np.issubdtype(poses.dtype, np.floating)):
            raise ValueError(f'Expected unique 5,120 FIT-only student scenes with 64 floating-point trajectories: {path}')
        network_poses = np.asarray(poses, dtype=np.float32)
        if not np.isfinite(network_poses).all():
            raise ValueError(f'Nonfinite values in supplied student commands: {path}')
        cells[name] = dict(tokens=tokens, poses=network_poses, path=data, sha256=receipt['actions_sha256'])
    if bone == 'release' and read(DSW / 'complete.json')['native_scoring_horizon'] > 8:
        data = REFERENCE / 'teacher.npz'
        signed = read(REFERENCE / 'complete.json')['teacher_npz_sha256']
        if teacher.sha(data) != signed:
            raise ValueError('Archived teacher actions for the fifth control changed')
        with np.load(data, allow_pickle=False) as z:
            tokens, poses = z['tokens'].astype(str), z['proposals']
        if set(tokens) != set(tokens_expected) or poses.shape != (len(tokens_expected), 64, 8, 3):
            raise ValueError('Wrong teacher bank input for the source-matched control')
        cells['teacher8-control'] = dict(tokens=tokens, poses=poses, path=data, sha256=signed)
    for cell in cells.values():
        cell['by_token'] = {t: i for i, t in enumerate(cell['tokens'])}
    return tokens_expected, cells


def build_plan(root, bone):
    approved = read(DSW / 'complete.json')
    sample = DSW / 'native_logits.npz'
    if (approved['status'] != 'accepted' or approved['adapter'] != FORMULA
            or approved['outputs_sha256'] != teacher.sha(sample) or approved['cases'] != 8):
        raise RuntimeError('Real DSW external rescoring equality proof required')
    tokens, cells = inputs(bone)
    rows = ordered_rows(tokens)
    path = root / 'rows.json'
    write_json(path, rows)
    settings = dict(bone=bone, count=len(rows), adapter=FORMULA, rows_sha256=teacher.sha(path),
            checkpoint_sha256=teacher.sha(teacher.ROOT / 'source.json'), dsw_sha256=teacher.sha(DSW / 'complete.json'),
            input_sha256={n: cell['sha256'] for n, cell in cells.items()},
            native_scoring_horizon=approved['native_scoring_horizon'],
            cases=[item['token'] for item in approved['per_token']], arithmetic='conditional-64-slot-author-clover',
            output_metrics=['W4S-v1 normalized source score', 'W4S-v2 author 2.1 normalized source score'])
    write_json(root / 'plan.json', settings)
    return settings, rows


def read_arrays(path, expected_names, expected_tokens):
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {'tokens', *expected_names} or z['tokens'].tolist() != expected_tokens:
            raise ValueError(f'Unexpected W4S slot-set cohort or scenario ordering: {path}')
        data = {k: z[k] for k in expected_names}
    for array in data.values():
        if (array.shape != (len(expected_tokens), 64, 2) or array.dtype != np.dtype('float32')
                or not np.isfinite(array).all() or (array < 0).any() or (array > 1.000001).any()):
            raise ValueError(f'Bad W4S projected fit values: {path}')
    return data


def gate_worker(scorer, rows, root, rank, plan_sha, device):
    with np.load(DSW / 'native_logits.npz', allow_pickle=False) as pinned:
        ordered = pinned['tokens'].tolist()
        token = ordered[rank % len(ordered)]
        fixture = pinned['logits'][rank % len(ordered)]
    row = next(r for r in rows if r['token'] == token)
    details, observed, spent = assay(scorer, [row])
    if not details[0]['native_horizon']['exact_logits'] or not np.array_equal(observed[0], fixture):
        raise RuntimeError(f'External W4S exact-world gate differed on {token}')
    proof = dict(device=device, partition=rank, plan_sha256=plan_sha, token=token, seconds=spent,
                 native_scoring_horizon=scorer.model.poses_num, full_native_bitwise=True,
                 exact_fixture=details[0]['native_horizon'], executable8_fixture=details[0]['executable_8'])
    write_json(root / 'gate' / f'rank{rank:02d}.json', proof)
    timeout = monotonic() + 180
    accepted = root / 'gate' / 'accepted.json'
    while not accepted.exists():
        if monotonic() >= timeout:
            raise TimeoutError('External action scoring 16-PPU gate not accepted')
        sleep(.25)
    if read(accepted)['plan_sha256'] != plan_sha:
        raise ValueError('Stale external W4S physical gate')


def worker(root, rank):
    import torch

    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'PPU-ZW810E':
        raise RuntimeError('Expected exactly one project PPU per world label worker')
    device = str(torch.cuda.get_device_properties(0).uuid)
    plan = read(root / 'plan.json')
    rows = read(root / 'rows.json')
    plan_sha = teacher.sha(root / 'plan.json')
    if teacher.sha(root / 'rows.json') != plan['rows_sha256']:
        raise ValueError('Input scene table changed')
    _, cells = inputs(plan['bone'])
    if {n: cell['sha256'] for n, cell in cells.items()} != plan['input_sha256']:
        raise ValueError('Student action set differs from externally bound inputs')
    scorer = ExternalScorer()
    gate_worker(scorer, rows, root, rank, plan_sha, device)
    for i, chunk in list(enumerate(batches(rows, CHUNK)))[rank::CUDA_COUNT]:
        path = root / 'chunks' / f'chunk{i:05d}.npz'
        receipt = path.with_suffix('.json')
        tokens = [r['token'] for r in chunk]
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if receipt.is_file():
                old = read(receipt)
                if old['plan_sha256'] != plan_sha or old['chunk_sha256'] != teacher.sha(path):
                    raise ValueError(f'Changed world label shard {path}')
                read_arrays(path, cells, tokens)
                continue
            start = monotonic()
            output = {name: [] for name in cells}
            for row in chunk:
                token = row['token']
                context = scorer.context(scorer.sensors(row))
                for name, cell in cells.items():
                    positions = cell['poses'][cell['by_token'][token]][None]
                    logits = scorer.scores(positions, context).cpu().numpy()
                    if not np.isfinite(logits).all():
                        raise ValueError(f'Nonfinite native World4Scorer logits: {token} {name}')
                    output[name].append(values(logits)[0])
            result = {key: np.stack(value) for key, value in output.items()}
            write_arrays(path, dict(tokens=np.asarray(tokens), **result))
            write_json(receipt, dict(count=len(tokens), plan_sha256=plan_sha, chunk_sha256=teacher.sha(path),
                                     device=device, elapsed_s=monotonic() - start))
            print(path.name, len(tokens), monotonic() - start, flush=True)


def combine(bone, root, rows, started):
    _, cells = inputs(bone)
    plan_sha = teacher.sha(root / 'plan.json')
    chunks = []
    devices = set()
    for i, batch in enumerate(batches(rows, CHUNK)):
        path = root / 'chunks' / f'chunk{i:05d}.npz'
        rec = read(path.with_suffix('.json'))
        if rec['plan_sha256'] != plan_sha or rec['chunk_sha256'] != teacher.sha(path) or rec['count'] != len(batch):
            raise ValueError(f'Failed signed score chunk {path}')
        chunks.append(read_arrays(path, cells, [r['token'] for r in batch]))
        devices.add(rec['device'])
    if len(devices) != CUDA_COUNT:
        raise ValueError('External scorer did not process all 16 physical devices')
    physical_index = {r['token']: i for i, r in enumerate(rows)}
    gate = root / 'gate/accepted.json'
    good = read(gate)
    for name, cell in cells.items():
        path = OUT / ('teacher8-control' if name == 'teacher8-control' else f'{bone}/{name}')
        path.mkdir(exist_ok=True, parents=True)
        order = [physical_index[t] for t in cell['tokens']]
        payload = path / 'values.npz'
        write_arrays(payload, dict(tokens=cell['tokens'], values=np.concatenate([c[name] for c in chunks])[order]))
        record = dict(status='accepted', cohort='project-TRAIN-registered-FIT', bone=bone, arm=name, count=len(rows),
                      slots=64, input_horizon=8, scoring_horizon=good['native_scoring_horizon'],
                      adapter=FORMULA, author_v2_comfort=2.1,
                      values_sha256=teacher.sha(payload), input_actions_sha256=cell['sha256'],
                      whole_set_attention=True, plan_sha256=plan_sha, gate_sha256=teacher.sha(gate),
                      full_native_logit_max_abs=good['native_max_abs'],
                      executable8_top1_matches=good['executable8_top1_matches'],
                      executable8_max_abs=good['executable8_max_abs'], physical_devices=sorted(devices),
                      elapsed_s=monotonic() - started)
        write_json(path / 'complete.json', record)
        print(name, {k: v for k, v in record.items() if k != 'physical_devices'}, flush=True)


def launch(bone):
    if socket.gethostname() != f'{JOBS[bone]}-master-0' or not os.environ.get('COMPUTE_POOL_TASK'):
        raise RuntimeError('External world scoring is only allowed on the assigned physical node')
    started = monotonic()
    root = OUT / f'{bone}-work'
    for sub in ('gate', 'logs', 'chunks'):
        (root / sub).mkdir(exist_ok=True, parents=True)
    _, rows = build_plan(root, bone)
    sha = teacher.sha(root / 'plan.json')
    cpus = sorted(os.sched_getaffinity(0))
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices)) != CUDA_COUNT or len(cpus) < CUDA_COUNT:
        raise RuntimeError('External World4Scorer expected 16 PPUs and available host cores')
    workers = {}
    with ExitStack() as files:
        try:
            for rank, device in enumerate(devices):
                cpumask = ','.join(map(str, cpus[rank::CUDA_COUNT]))
                log = files.enter_context((root / 'logs' / f'rank{rank:02d}.log').open('a'))
                launcher = ['taskset', '-c', cpumask, sys.executable, '-Bu', __file__, 'worker', bone, '--rank', str(rank)]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                           PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                workers[rank] = subprocess.Popen(launcher, stdout=log, stderr=subprocess.STDOUT, env=env)
            while workers:
                for rank, proc in list(workers.items()):
                    rc = proc.poll()
                    if rc is not None:
                        if rc:
                            raise RuntimeError(f'External W4S rank {rank} exited {rc}')
                        del workers[rank]
                marker = root / 'gate/accepted.json'
                receipts = [root / 'gate' / f'rank{rank:02d}.json' for rank in range(CUDA_COUNT)]
                if not marker.is_file() and all(path.is_file() for path in receipts):
                    evidence = [read(path) for path in receipts]
                    physical = {item['device'] for item in evidence}
                    tokens = {item['token'] for item in evidence}
                    if (len(physical) != CUDA_COUNT or len(tokens) != 8
                            or any(item['plan_sha256'] != sha or not item['full_native_bitwise']
                                   or item['native_scoring_horizon'] != read(root / 'plan.json')['native_scoring_horizon']
                                   for item in evidence)):
                        raise RuntimeError('Wrong external W4S gate coverage or exactness')
                    write_json(marker, dict(status='accepted', plan_sha256=sha, devices=sorted(physical), cases=sorted(tokens),
                       native_scoring_horizon=evidence[0]['native_scoring_horizon'],
                       native_max_abs=max(x['exact_fixture']['max_abs'] for x in evidence),
                       executable8_max_abs=max(x['executable8_fixture']['max_abs'] for x in evidence),
                       executable8_top1_matches=[sum(x['executable8_fixture']['top1_equal'][i] for x in evidence)
                                                 for i in (0, 1)]))
                if workers:
                    sleep(.3)
        finally:
            for proc in workers.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in workers.values():
                proc.wait()
    combine(bone, root, rows, started)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('launch', 'worker'))
    p.add_argument('bone', choices=tuple(JOBS))
    p.add_argument('--rank', type=int)
    o = p.parse_args()
    if o.mode == 'launch':
        launch(o.bone)
    else:
        worker(OUT / f'{o.bone}-work', o.rank)


if __name__ == '__main__':
    main()
