"""Checkpoint the serial shards and run their remaining suffix with CPU prefetch."""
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

from dlc_train_autolabel import (
    COMPARE, GROUP as SERIAL_GROUP, LANES, POOL, RUN as SERIAL_RUN, SHARDS,
    lane_dir as serial_lane, load_shard, optional_json, partition_roster, verify_pause,
)
from train_autolabel import (
    COMMIT_SIZE, INPUT, ROOT, committed_chunks, digest, frozen, read, utc_now,
    validate_label, verify, write,
)

sys.path.insert(0, str(POOL))
from poollib.common import process_identity
from poollib.monitor import progress

RUN = ROOT / 'dlc-prefetch'
GROUP = SERIAL_GROUP + '-prefetch'
PROBE = ROOT / 'prefetch-probe/receipt.json'


def shard_dir(number):
    return RUN / f'shard-{number:02d}'


def lane_chunks(number, rank):
    return shard_dir(number) / f'rank-{rank:02d}' / 'chunks'


def cutover(number):
    """Signal only the verified serial task on this node, then validate its final checkpoint."""
    probe = read(PROBE)
    if probe['status'] != 'PASS' or probe['mismatches'] or probe['speedup_pct'] <= 0:
        raise ValueError('CPU prefetch has not passed matched-scene acceptance')
    task_id = f'{SERIAL_GROUP}-{number:02d}'
    pool = Path(os.environ['COMPUTE_POOL_DIRECTORY'])
    claim = pool / 'claims' / task_id
    started = read(claim / 'STARTED.json')
    if (started['task'] != task_id or started['owner']['node'] != os.environ['COMPUTE_POOL_NODE']
            or started['command'][-2:] != [str(INPUT.parents[1] / 'code/run-dlc-train-autolabel.sh'), str(number)]):
        raise ValueError(f'Unexpected local serial task identity for {task_id}')
    identity = started['identity']
    pid = identity['pid']
    proc = Path(f'/proc/{pid}')
    with_pidfd = os.pidfd_open(pid)
    try:
        cmdline = (proc / 'cmdline').read_bytes().split(b'\0')[:-1]
        if (process_identity(pid) != identity or proc.stat().st_uid != os.getuid()
                or os.getpgid(pid) != started['pgid']
                or cmdline[-3:] != [str(INPUT.parents[1] / 'code/dlc_train_autolabel.py').encode(),
                                    b'shard', str(number).encode()]):
            raise ValueError(f'Process was replaced or does not match {task_id}')
        signal.pidfd_send_signal(with_pidfd, signal.SIGTERM)
    finally:
        os.close(with_pidfd)
    result_path = pool / 'results' / f'{task_id}.json'
    for _ in range(45):
        result = optional_json(result_path)
        if result:
            break
        time.sleep(2)
    else:
        raise TimeoutError(f'No serial task exit receipt for {task_id}')
    if result['status'] != 'FAILED' or result['returncode'] != 143:
        raise ValueError(f'Unexpected serial task exit for {task_id}: {result}')
    save_serial_checkpoint(number, task_id, result_path)


def save_serial_checkpoint(number, task_id, result_path):
    shard, lanes = load_shard(number)
    lane_receipts = []
    with (SERIAL_RUN / f'shard-{number:02d}/lease.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for rank, rows in enumerate(lanes):
            blocks = []
            offset = 0
            failed = 0
            paths = serial_lane(number, rank) / 'chunks'
            for block in committed_chunks(rows, paths):
                for label, row in zip(block, rows[offset:offset + len(block)], strict=True):
                    if 'error' in label:
                        failed += 1
                    else:
                        validate_label(label, row)
                blocks.append({'size': len(block), 'sha256': digest(paths / f'{offset:06d}.json')})
                offset += len(block)
            lane_receipts.append({'rank': rank, 'committed': offset, 'failed': failed, 'chunks': blocks})
    done = sum(row['committed'] for row in lane_receipts)
    root = shard_dir(number)
    root.mkdir(parents=True, exist_ok=True)
    write(root / 'READY.json', {
        'status': 'CHECKPOINT_VERIFIED', 'time': utc_now(), 'shard': number, 'serial_task_id': task_id,
        'serial_result_sha256': digest(result_path), 'manifest_sha256': shard['sha256'],
        'serial_committed': done, 'remaining': shard['total'] - done, 'lanes': lane_receipts,
        'probe_sha256': digest(PROBE),
    })
    print(f'Shard {number}: preserved {done} committed serial samples', flush=True)


def pending_shard(number):
    part, lanes = load_shard(number)
    checkpoint = read(shard_dir(number) / 'READY.json')
    if (checkpoint['status'] != 'CHECKPOINT_VERIFIED' or checkpoint['shard'] != number
            or checkpoint['manifest_sha256'] != part['sha256'] or checkpoint['probe_sha256'] != digest(PROBE)
            or len(checkpoint['lanes']) != LANES):
        raise ValueError(f'Prefetch handover receipt does not match shard {number}')
    suffix = []
    for rank, (rows, lane) in enumerate(zip(lanes, checkpoint['lanes'], strict=True)):
        if lane['rank'] != rank or not 0 <= lane['committed'] <= len(rows):
            raise ValueError(f'Invalid serial checkpoint count on shard {number} rank {rank}')
        suffix.append(rows[lane['committed']:])
    if sum(map(len, suffix)) != checkpoint['remaining']:
        raise ValueError(f'Shard {number} remaining count disagrees')
    return checkpoint, lanes, suffix


def run_rank(number, rank, attempt):
    import torch
    import annotate
    from annotate_prefetch import generate, prefetch, prepare

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'PPU-ZW810E':
        raise RuntimeError('Expected one allocated PPU-ZW810E per rank')
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    _, _, lanes = pending_shard(number)
    rows = lanes[rank]
    chunks = lane_chunks(number, rank)
    chunks.mkdir(parents=True, exist_ok=True)
    done = 0
    failed = 0
    seconds = 0.0
    rank_status = attempt / f'rank-{rank:02d}.json'

    def publish(status):
        write(rank_status, {'time': utc_now(), 'status': status, 'attempted': done, 'failed': failed,
                            'seconds_per_sample': seconds / measured if measured else None})

    for block in committed_chunks(rows, chunks):
        done += len(block)
        failed += sum('error' in row for row in block)
    if done == len(rows):
        measured = 0
        publish('ALL_ATTEMPTED')
        return 0

    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    measured = 0
    publish('LOADING_MODEL')
    time.sleep(0.4 * rank)
    model = annotate.load_model()
    reference = SERIAL_RUN / 'parity-reference.json'
    if digest(reference) != read(SERIAL_RUN / 'checkpoint.json')['parity_sha256']:
        raise ValueError('DSW reference set changed')
    probe = read(reference)[rank]
    # Overlap preparation on the parity case too.
    with_prefetch = [probe['row'], rows[done]]
    samples = prefetch(model, with_prefetch, INPUT)
    try:
        _, future = next(samples)
        label = generate(model, probe['row'], future.result())
        validate_label(label, probe['row'])
        actual = {key: label[key] for key in COMPARE}
        parity = actual == probe['label']
        write(attempt / f'rank-{rank:02d}-parity.json', {
            'status': 'PASS' if parity else 'MISMATCH', 'token': probe['row']['token'],
            **({} if parity else {'reference': probe['label'], 'actual': actual}),
        })
        if not parity:
            raise ValueError(f"Prefetch replay differs for {probe['row']['token']}")
    finally:
        samples.close()

    block = []
    offset = done
    for row, future in prefetch(model, rows[done:], INPUT):
        if stopped:
            break
        tick = time.monotonic()
        try:
            try:
                prepared = future.result()
            except OSError as error:
                if error.errno not in (errno.ESTALE, errno.ENOENT, errno.EAGAIN):
                    raise
                time.sleep(0.5)
                prepared = prepare(model, row, INPUT)
            label = generate(model, row, prepared)
        except (OSError, ValueError) as error:
            if isinstance(error, OSError) and error.errno in (errno.ESTALE, errno.EAGAIN):
                raise
            label = {'token': row['token'], 'error': str(error), 'error_type': type(error).__name__}
            failed += 1
        else:
            validate_label(label, row)
        elapsed = time.monotonic() - tick
        label['seconds'] = elapsed
        seconds += elapsed
        measured += 1
        done += 1
        block.append(label)
        if len(block) == COMMIT_SIZE or done == len(rows) or stopped:
            write(chunks / f'{offset:06d}.json', block)
            offset = done
            block = []
            publish('RUNNING')
    if block:
        write(chunks / f'{offset:06d}.json', block)
    publish('ALL_ATTEMPTED' if done == len(rows) else 'INTERRUPTED')
    return 0 if done == len(rows) else 143


def checked_blocks(number, checkpoint, original, suffix, include_serial):
    for rank, rows in enumerate(original):
        old = checkpoint['lanes'][rank]
        offset = 0
        if include_serial:
            chunks = serial_lane(number, rank) / 'chunks'
            for block, meta in zip(committed_chunks(rows, chunks), old['chunks'], strict=True):
                if len(block) != meta['size'] or digest(chunks / f'{offset:06d}.json') != meta['sha256']:
                    raise ValueError(f'Shard {number} rank {rank} serial commit changed after switch')
                offset += len(block)
                yield block
            if offset != old['committed']:
                raise ValueError(f'Shard {number} rank {rank} serial count changed after switch')
        offset = 0
        for block in committed_chunks(suffix[rank], lane_chunks(number, rank)):
            for label, row in zip(block, suffix[rank][offset:offset + len(block)], strict=True):
                if 'error' not in label:
                    validate_label(label, row)
            offset += len(block)
            yield block
        if offset != len(suffix[rank]):
            raise ValueError(f'Shard {number} rank {rank} did not commit its whole suffix')


def run_shard(number):
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices) != LANES or len(set(devices)) != LANES or not all(devices):
        raise ValueError(f'Expected 16 allocated devices, received {devices}')
    frozen()
    checkpoint, original, suffix = pending_shard(number)
    root = shard_dir(number)
    ident = os.environ['COMPUTE_POOL_TASK']
    attempt = root / 'attempts' / ident
    attempt.mkdir(parents=True, exist_ok=False)
    with (root / 'lease.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_children(number, devices, attempt, checkpoint['remaining'])
        counts = [len(suffix[rank]) for rank in range(LANES)]
        failed = sum('error' in label for block in checked_blocks(number, checkpoint, original, suffix, False)
                     for label in block)
        write(root / 'ACCEPTED.json', {
            'status': 'PASS' if not failed else 'COMPLETE_WITH_FAILURES', 'shard': number,
            'task_id': ident, 'node': os.environ['COMPUTE_POOL_NODE'], 'time': utc_now(), 'devices': LANES,
            'total': sum(counts), 'failed': failed, 'labeled': sum(counts) - failed,
            'serial_committed': checkpoint['serial_committed'], 'ready_sha256': digest(root / 'READY.json'),
        })


def run_children(number, devices, attempt, total):
    children = []
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    progress(0, total, 'prefetch-load-and-parity')
    try:
        for rank, device in enumerate(devices):
            if stopped:
                raise SystemExit(143)
            cache = attempt / f'cache-{rank:02d}'
            cache.mkdir()
            env = os.environ | {'CUDA_VISIBLE_DEVICES': device, 'XDG_CACHE_HOME': str(cache)}
            cmd = [sys.executable, '-B', '-u', __file__, 'rank', str(number), str(rank), str(attempt)]
            with (attempt / f'rank-{rank:02d}.log').open('wb') as log:
                children.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
        last_done = 0
        while not stopped:
            codes = [child.poll() for child in children]
            bad = {rank: code for rank, code in enumerate(codes) if code not in (None, 0)}
            if bad:
                raise RuntimeError(f'Shard {number} prefetch rank exits {bad}. Logs: {attempt}')
            states = [optional_json(attempt / f'rank-{rank:02d}.json') for rank in range(LANES)]
            done = max(last_done, sum(state.get('attempted', 0) for state in states))
            all_ready = all(row.get('status') in ('RUNNING', 'ALL_ATTEMPTED') for row in states)
            progress(done, total, 'prefetch-committed' if all_ready else 'prefetch-load-and-parity')
            write(attempt / 'progress.json', {
                'time': utc_now(), 'total': total, 'attempted': done,
                'failed': sum(state.get('failed', 0) for state in states),
                'rank_seconds_per_sample': [state.get('seconds_per_sample') for state in states],
            })
            last_done = done
            if all(code == 0 for code in codes):
                if not all_ready or done != total:
                    raise ValueError(f'Shard {number} prefetch exited before the full suffix was committed')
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
    _, pending, dsw = verify_pause()
    partition_roster(pending[len(dsw):])
    receipts = []
    parts = []
    for number in SHARDS:
        checkpoint, original, suffix = pending_shard(number)
        root = shard_dir(number)
        result = read(root / 'ACCEPTED.json')
        queued = read(POOL / 'pools/main/results' / f"{result['task_id']}.json")
        if (queued['status'] != 'COMPLETE' or result['shard'] != number
                or result['status'] not in ('PASS', 'COMPLETE_WITH_FAILURES')
                or result['total'] != checkpoint['remaining'] or result['devices'] != LANES
                or result['ready_sha256'] != digest(root / 'READY.json')):
            raise ValueError(f'Shard {number} prefetch acceptance receipt is inconsistent')
        receipts.append(result)
        parts.append(checked_blocks(number, checkpoint, original, suffix, True))
    verify(chain.from_iterable(parts), receipts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('cutover', 'seal', 'shard', 'rank', 'accept'))
    p.add_argument('number', type=int, nargs='?', choices=SHARDS)
    p.add_argument('rank', type=int, nargs='?', choices=range(LANES))
    p.add_argument('attempt', type=Path, nargs='?')
    args = p.parse_args()
    if args.action == 'accept':
        accept()
    elif args.action == 'cutover':
        cutover(args.number)
    elif args.action == 'seal':
        task_id = f'{SERIAL_GROUP}-{args.number:02d}'
        result_path = POOL / 'pools/main/results' / f'{task_id}.json'
        result = read(result_path)
        if result['status'] != 'FAILED' or result['returncode'] != 143:
            raise ValueError('Serial task does not have a verified graceful-stop receipt')
        save_serial_checkpoint(args.number, task_id, result_path)
    elif args.action == 'shard':
        run_shard(args.number)
    else:
        return run_rank(args.number, args.rank, args.attempt)


if __name__ == '__main__':
    raise SystemExit(main())
