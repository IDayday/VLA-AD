"""Resume official Super TRAIN labels in three public-pool 16-card shards."""
import argparse
import errno
import fcntl
from itertools import chain
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from train_autolabel import (
    INPUT, ROOT, TASK, committed_chunks, digest, frozen, read, run_labels,
    utc_now, validate_label, verify, write,
)

POOL = TASK.parents[1] / 'compute-pool'
RUN = ROOT / 'dlc-handover'
GROUP = 'loopvla-b2-super-train-autolabel'
LANES = 16
SHARDS = range(1, 4)
COMPARE = ('raw_text', 'coc', 'seed', 'generation_attempts', 'conditioning', 'camera_paths_by_frame')


def shard_dir(number):
    return RUN / f'shard-{number:02d}'


def spread(rows, count):
    """Balance lane sizes while keeping nearby frames together in blocks."""
    base, remainder = divmod(len(rows), count)
    targets = [base + (i < remainder) for i in range(count)]
    parts = [[] for _ in targets]
    offset = 0
    while offset < len(rows):
        for part, target in zip(parts, targets):
            size = min(32, target - len(part))
            part.extend(rows[offset:offset + size])
            offset += size
    return parts


def verify_pause():
    scope, pending = frozen()
    paused = read(ROOT / 'PAUSED.json')
    chunk_list = ROOT / 'paused-chunks.json'
    if (paused['status'] != 'PAUSED_CHECKPOINT_VERIFIED'
            or paused['paused_chunks_sha256'] != digest(chunk_list)
            or paused['failed'] != 0
            or any(paused[name] != scope['sha256'][path] for name, path in (
                ('manifest_sha256', 'manifest.json'), ('pending_sha256', 'pending.json'),
                ('reused_sha256', 'reused-labels.jsonl')))):
        raise ValueError('DSW pause does not match the frozen inputs')
    committed = []
    recorded_chunks = read(chunk_list)
    for block, receipt in zip(committed_chunks(pending), recorded_chunks, strict=True):
        path = f'chunks/{len(committed):06d}.json'
        if (receipt['file'] != path or receipt['first_offset'] != len(committed)
                or receipt['size'] != len(block) or receipt['last_token'] != block[-1]['token']
                or digest(ROOT / path) != receipt['sha256']):
            raise ValueError(f'DSW chunk differs from pause receipt: {path}')
        for label, row in zip(block, pending[len(committed):len(committed) + len(block)], strict=True):
            validate_label(label, row)
        committed.extend(block)
    if (len(committed) != paused['new_attempted'] or len(recorded_chunks) != paused['checkpoint_shards']
            or paused['labeled'] != len(committed) + scope['reused']
            or committed[-1]['token'] != paused['last_token']
            or pending[len(committed)]['token'] != paused['next_token']
            or len(pending) - len(committed) != paused['new_pending']):
        raise ValueError('DSW checkpoint boundary differs from its receipt')
    return scope, pending, committed


def prepare():
    scope, pending, committed = verify_pause()
    remaining = pending[len(committed):]
    RUN.mkdir(exist_ok=True)
    if (RUN / 'checkpoint.json').exists():
        partition_roster(remaining)
        print('DLC handover checkpoint already verified', flush=True)
        return
    if any(shard_dir(number).exists() for number in SHARDS):
        raise ValueError('Partial handover directories exist without a frozen checkpoint')
    parity = RUN / 'parity-reference.json'
    write(parity, [
        {'row': pending[i], 'label': {k: committed[i][k] for k in COMPARE}}
        for i in (rank * len(committed) // LANES for rank in range(LANES))
    ])
    shards = []
    for number, rows in zip(SHARDS, spread(remaining, len(SHARDS)), strict=True):
        root = shard_dir(number)
        root.mkdir()
        lanes = spread(rows, LANES)
        path = root / 'manifest.json'
        write(path, lanes)
        shards.append({'shard': number, 'total': len(rows), 'lanes': [len(lane) for lane in lanes],
                       'sha256': digest(path)})
    write(RUN / 'checkpoint.json', {
        'status': 'FROZEN', 'time': utc_now(), 'group': GROUP, 'scope': scope['total'],
        'dsw_checkpoint_sha256': digest(ROOT / 'PAUSED.json'), 'dsw_committed': len(committed),
        'reused': scope['reused'], 'remaining': len(remaining), 'shards': shards,
        'parity_sha256': digest(parity),
    })
    partition_roster(remaining)
    print({part['shard']: part['total'] for part in shards}, flush=True)


def load_shard(number):
    checkpoint = read(RUN / 'checkpoint.json')
    receipt = checkpoint['shards'][number - 1]
    path = shard_dir(number) / 'manifest.json'
    if receipt['shard'] != number or digest(path) != receipt['sha256']:
        raise ValueError(f'Unexpected shard manifest {path}')
    lanes = read(path)
    if len(lanes) != LANES or [len(lane) for lane in lanes] != receipt['lanes']:
        raise ValueError(f'Unexpected lane sizes for {path}')
    return receipt, lanes


def partition_roster(remaining):
    checkpoint = read(RUN / 'checkpoint.json')
    if (checkpoint['dsw_checkpoint_sha256'] != digest(ROOT / 'PAUSED.json')
            or checkpoint['remaining'] != len(remaining)):
        raise ValueError('The handover was made for a different DSW pause')
    expected = {row['token']: row for row in remaining}
    actual = {}
    for number in SHARDS:
        receipt, lanes = load_shard(number)
        rows = list(chain.from_iterable(lanes))
        if len(rows) != receipt['total']:
            raise ValueError(f'Shard {number} total differs from manifest')
        for row in rows:
            token = row['token']
            if token in actual:
                raise ValueError(f'Duplicate DLC token {token}')
            actual[token] = row
    if len(expected) != len(remaining) or actual != expected:
        raise ValueError('DLC shards do not cover exactly the DSW remainder')


def optional_json(path):
    for delay in (0, 0.2, 0.5, 1):
        if delay:
            time.sleep(delay)
        try:
            return read(path)
        except FileNotFoundError:
            return {}
        except OSError as error:
            if error.errno != errno.ESTALE or delay == 1:
                raise


def lane_dir(number, rank):
    return shard_dir(number) / f'rank-{rank:02d}'


def run_rank(number, rank, attempt):
    import torch
    import annotate

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'PPU-ZW810E':
        raise RuntimeError('Expected one allocated PPU-ZW810E per inference process')
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    _, lanes = load_shard(number)
    rows = lanes[rank]
    root = lane_dir(number, rank)
    chunks = root / 'chunks'
    chunks.mkdir(parents=True, exist_ok=True)
    status_path = attempt / f'rank-{rank:02d}.json'

    def notify(done, errors, recent, status, last):
        write(status_path, {
            'time': utc_now(), 'status': status, 'attempted': done, 'total': len(rows),
            'failed': sum(errors.values()), 'last_token': last,
            'recent_samples': len(recent),
            'seconds_per_sample': round(sum(recent) / len(recent), 3) if recent else None,
        })

    def load_model():
        time.sleep(0.4 * rank)
        reference = RUN / 'parity-reference.json'
        if digest(reference) != read(RUN / 'checkpoint.json')['parity_sha256']:
            raise ValueError('The DSW reference file changed')
        probe = read(reference)[rank]
        tick = time.monotonic()
        model = annotate.load_model()
        label = annotate.label(model, probe['row'], INPUT)
        validate_label(label, probe['row'])
        actual = {key: label[key] for key in COMPARE}
        status = 'PASS' if actual == probe['label'] else 'MISMATCH'
        evidence = {'status': status, 'token': probe['row']['token'], 'rank': rank,
                    'device': os.environ['CUDA_VISIBLE_DEVICES'], 'time': utc_now(),
                    'load_and_probe_seconds': round(time.monotonic() - tick, 1)}
        if status != 'PASS':
            evidence.update(reference=probe['label'], actual=actual)
        write(attempt / f'rank-{rank:02d}-parity.json', evidence)
        if status != 'PASS':
            raise ValueError(f"DSW annotation parity failed for {probe['row']['token']}")
        return model

    return run_labels(rows, chunks, load_model, notify, retry_io=True)


def shard_blocks(number, lanes):
    for rank, rows in enumerate(lanes):
        offset = 0
        for block in committed_chunks(rows, lane_dir(number, rank) / 'chunks'):
            for label, row in zip(block, rows[offset:offset + len(block)], strict=True):
                if 'error' not in label:
                    validate_label(label, row)
            offset += len(block)
            yield block
        if offset != len(rows):
            raise ValueError(f'Shard {number} rank {rank} only committed {offset}/{len(rows)}')


def run_shard(number):
    sys.path.insert(0, str(POOL))
    from poollib.monitor import progress

    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices) != LANES or len(set(devices)) != LANES or not all(devices):
        raise ValueError(f'Expected 16 allocated devices, received {devices}')
    scope, _ = frozen()
    checkpoint = read(RUN / 'checkpoint.json')
    if checkpoint['scope'] != scope['total'] or checkpoint['dsw_checkpoint_sha256'] != digest(ROOT / 'PAUSED.json'):
        raise ValueError('DSW checkpoint identity changed before running the shard')
    receipt, lanes = load_shard(number)
    root = shard_dir(number)
    task_id = os.environ['COMPUTE_POOL_TASK']
    attempt = root / 'attempts' / task_id
    attempt.mkdir(parents=True, exist_ok=False)
    with (root / 'lease.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_children(number, receipt, devices, attempt, progress)
        failed = sum('error' in label for block in shard_blocks(number, lanes) for label in block)
        write(root / 'ACCEPTED.json', {
            'status': 'PASS' if not failed else 'COMPLETE_WITH_FAILURES',
            'time': utc_now(), 'task_id': task_id, 'node': os.environ['COMPUTE_POOL_NODE'],
            'shard': number, 'devices': LANES, 'total': receipt['total'],
            'labeled': receipt['total'] - failed, 'failed': failed, 'manifest_sha256': receipt['sha256'],
        })


def run_children(number, receipt, devices, attempt, progress):
    children = []
    interrupted = False
    total = receipt['total']

    def stop(*_):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    progress(0, total, 'loading-and-dsw-parity')
    try:
        for rank, device in enumerate(devices):
            if interrupted:
                raise SystemExit(143)
            cache = attempt / f'cache-{rank:02d}'
            cache.mkdir()
            env = os.environ | {'CUDA_VISIBLE_DEVICES': device, 'XDG_CACHE_HOME': str(cache)}
            command = [sys.executable, '-B', '-u', __file__, 'rank', str(number),
                       '--rank', str(rank), '--attempt', str(attempt)]
            with (attempt / f'rank-{rank:02d}.log').open('wb') as log:
                children.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
        last_done = -1
        while not interrupted:
            codes = [child.poll() for child in children]
            failed = {rank: code for rank, code in enumerate(codes) if code not in (None, 0)}
            if failed:
                raise RuntimeError(f'Shard {number} rank failures {failed}. Logs: {attempt}')
            states = [optional_json(attempt / f'rank-{rank:02d}.json') for rank in range(LANES)]
            done = sum(state.get('attempted', 0) for state in states)
            all_ready = all(state.get('status') in ('RUNNING', 'ALL_ATTEMPTED') for state in states)
            failed_labels = sum(state.get('failed', 0) for state in states)
            shown = max(done, last_done)
            progress(shown, total, 'committed-labels' if all_ready else 'loading-and-dsw-parity')
            write(attempt / 'progress.json', {
                'time': utc_now(), 'attempted': done, 'total': total, 'failed': failed_labels,
                'active_or_complete': sum(state.get('status') in ('RUNNING', 'ALL_ATTEMPTED') for state in states),
                'rank_seconds_per_sample': [state.get('seconds_per_sample') for state in states],
            })
            last_done = shown
            if all(code == 0 for code in codes):
                if not all_ready or done != total:
                    raise ValueError(f'Shard {number} exited without complete rank receipts')
                return
            time.sleep(5)
        raise SystemExit(143)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        deadline = time.monotonic() + 20
        for child in children:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def accept():
    _, pending, committed = verify_pause()
    partition_roster(pending[len(committed):])
    results = []
    parts = []
    for number in SHARDS:
        receipt, lanes = load_shard(number)
        result = read(shard_dir(number) / 'ACCEPTED.json')
        queue = read(POOL / 'pools/main/results' / f"{result['task_id']}.json")
        if (queue['status'] != 'COMPLETE' or result['status'] not in ('PASS', 'COMPLETE_WITH_FAILURES')
                or result['shard'] != number or result['devices'] != LANES
                or result['manifest_sha256'] != receipt['sha256']
                or result['labeled'] + result['failed'] != receipt['total']):
            raise ValueError(f'Shard {number} does not have valid task and label receipts')
        results.append(result)
        parts.append(shard_blocks(number, lanes))
    verify(chain.from_iterable(parts), results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'shard', 'rank', 'accept'))
    parser.add_argument('number', type=int, nargs='?', choices=SHARDS)
    parser.add_argument('--rank', type=int, choices=range(LANES))
    parser.add_argument('--attempt', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'accept':
        accept()
    elif args.action == 'shard' and args.number is not None:
        run_shard(args.number)
    elif args.action == 'rank' and None not in (args.number, args.rank, args.attempt):
        return run_rank(args.number, args.rank, args.attempt)
    else:
        parser.error('Missing shard number, rank or attempt')


if __name__ == '__main__':
    raise SystemExit(main())
