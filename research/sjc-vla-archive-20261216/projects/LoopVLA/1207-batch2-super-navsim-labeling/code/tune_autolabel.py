"""Run official Super Auto-labeling on the frozen NAVTRAIN TUNE split."""
import argparse
from collections import Counter
import errno
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from dlc_train_autolabel import COMPARE, LANES, POOL, SHARDS, optional_json, spread
from train_autolabel import (
    COMMIT_SIZE, INPUT, ROOT as TRAIN, STAGE_ONE, TASK, committed_chunks,
    digest, execution_identity, read, utc_now, validate_label, write, write_jsonl,
)

RUN = TASK / 'work/tune-full-autolabel'
GROUP = 'loopvla-b2-super-tune-autolabel'
QUEUE = POOL / 'pools/main'


def shard_dir(number):
    return RUN / f'shard-{number:02d}'


def chunks_dir(number, rank):
    return shard_dir(number) / f'rank-{rank:02d}' / 'chunks'


def lane_labels(number, rank, rows):
    offset = 0
    for block in committed_chunks(rows, chunks_dir(number, rank)):
        proposed = rows[offset:offset + len(block)]
        for label, row in zip(block, proposed, strict=True):
            if 'error' not in label:
                validate_label(label, row)
        offset += len(block)
        yield block
    if offset != len(rows):
        raise ValueError(f'TUNE shard {number}, rank {rank}: {offset}/{len(rows)} committed')


def prepare_scope():
    RUN.mkdir(exist_ok=True)
    path = RUN / 'scope.json'
    if path.is_file():
        check_scope()
        return read(path)
    train_scope = read(TRAIN / 'scope.json')
    source = INPUT / 'manifest.json'
    if train_scope['identity'] != execution_identity() or digest(source) != train_scope['input_manifest_sha256']:
        raise ValueError('The accepted TRAIN input or model identity changed')
    rows = sorted((row for row in read(source) if row['split'] == 'TUNE'),
                  key=lambda row: (row['log_name'], row['frame_index'], row['token']))
    by_token = {row['token']: row for row in rows}
    if len(rows) != 17475 or len(by_token) != len(rows):
        raise ValueError('TUNE membership differs from the frozen split')
    gaps = [row for row in rows if row['status'] != 'ready']
    ready = {row['token'] for row in rows if row['status'] == 'ready'}
    validation = read(STAGE_ONE / 'rank-00-receipt.json')
    if validation['status'] != 'PASS' or validation['completed'] != validation['total']:
        raise ValueError('The DSW label smoke test has no successful receipt')
    reused = {}
    for path in sorted(STAGE_ONE.glob('rank-00-*.json')):
        if path.stem.endswith(('-errors', '-receipt')):
            continue
        for label in read(path):
            token = label['token']
            if label['split'] == 'TUNE' and token in ready:
                validate_label(label, by_token[token])
                if token in reused:
                    raise ValueError(f'Duplicate DSW TUNE label {token}')
                reused[token] = label | {'reused_from': 'accepted-dsw-smoke'}
    if len(reused) != 4:
        raise ValueError('Expected four accepted DSW TUNE labels')

    train_reference = TRAIN / 'dlc-handover/parity-reference.json'
    train_checkpoint = read(TRAIN / 'dlc-handover/checkpoint.json')
    if digest(train_reference) != train_checkpoint['parity_sha256']:
        raise ValueError('The accepted TRAIN parity reference changed')
    tune_refs = [{'row': by_token[token], 'label': {key: label[key] for key in COMPARE}}
                 for token, label in reused.items()]
    refs = tune_refs + read(train_reference)[:LANES - len(tune_refs)]
    write(RUN / 'parity-reference.json', refs)
    write(RUN / 'manifest.json', rows)
    write(RUN / 'missing-input.json', gaps)
    write_jsonl(RUN / 'reused-labels.jsonl', reused.values())

    shards = []
    pending = [row for row in rows if row['token'] in ready - reused.keys()]
    for number, part in zip(SHARDS, spread(pending, len(SHARDS)), strict=True):
        folder = shard_dir(number)
        folder.mkdir(exist_ok=True)
        file = folder / 'manifest.json'
        lanes = spread(part, LANES)
        write(file, lanes)
        shards.append({'shard': number, 'total': len(part), 'sha256': digest(file)})
    scope = {
        'status': 'FROZEN', 'time': utc_now(), 'split': 'TUNE', 'total': len(rows),
        'ready': len(ready), 'missing_input': len(gaps), 'reused': len(reused), 'pending': len(pending),
        'shards': shards, 'identity': execution_identity(), 'input_manifest_sha256': digest(source),
        'trajectory_sources': dict(Counter(row['trajectory_source'] for row in rows if row['token'] in ready)),
        'sha256': {name: digest(RUN / name) for name in
                   ('manifest.json', 'missing-input.json', 'reused-labels.jsonl', 'parity-reference.json')},
    }
    write(RUN / 'scope.json', scope)
    check_scope()
    return scope


def read_shard(scope, number):
    meta = scope['shards'][number - 1]
    path = shard_dir(number) / 'manifest.json'
    if meta['shard'] != number or digest(path) != meta['sha256']:
        raise ValueError(f'TUNE shard {number} manifest changed')
    lanes = read(path)
    if len(lanes) != LANES or sum(map(len, lanes)) != meta['total']:
        raise ValueError(f'TUNE shard {number} size differs from frozen receipt')
    return lanes


def check_scope():
    scope = read(RUN / 'scope.json')
    if (scope['status'] != 'FROZEN' or scope['split'] != 'TUNE'
            or scope['identity'] != execution_identity()
            or scope['input_manifest_sha256'] != digest(INPUT / 'manifest.json')):
        raise ValueError('TUNE execution or input identity changed')
    for name, checksum in scope['sha256'].items():
        if digest(RUN / name) != checksum:
            raise ValueError(f'TUNE frozen artifact changed: {name}')
    return scope


def run_rank(number, rank, attempt):
    import torch
    from annotate import load_model
    from annotate_prefetch import generate, prefetch, prepare

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'PPU-ZW810E':
        raise RuntimeError('Expected one allocated PPU-ZW810E')
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    scope = read(RUN / 'scope.json')
    rows = read_shard(scope, number)[rank]
    chunks = chunks_dir(number, rank)
    chunks.mkdir(parents=True, exist_ok=True)
    done = failed = measured = 0
    seconds = 0.0
    for block in committed_chunks(rows, chunks):
        done += len(block)
        failed += sum('error' in row for row in block)

    def publish(status):
        write(attempt / f'rank-{rank:02d}.json', {
            'time': utc_now(), 'status': status, 'attempted': done, 'failed': failed,
            'seconds_per_sample': seconds / measured if measured else None,
        })

    if done == len(rows):
        publish('ALL_ATTEMPTED')
        return 0
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    publish('LOADING_MODEL')
    time.sleep(0.4 * rank)
    model = load_model()
    reference = RUN / 'parity-reference.json'
    if digest(reference) != scope['sha256'][reference.name]:
        raise ValueError('The DSW reference labels changed')
    probe = read(reference)[rank]
    with_probe = prefetch(model, [probe['row'], rows[done]], INPUT)
    try:
        _, staged = next(with_probe)
        label = generate(model, probe['row'], staged.result())
        validate_label(label, probe['row'])
        actual = {key: label[key] for key in COMPARE}
        parity = actual == probe['label']
        write(attempt / f'rank-{rank:02d}-parity.json', {
            'status': 'PASS' if parity else 'MISMATCH', 'token': probe['row']['token'],
            'split': probe['row']['split'],
            **({} if parity else {'reference': probe['label'], 'actual': actual}),
        })
        if not parity:
            raise ValueError(f"DSW replay differs for token {probe['row']['token']}")
    finally:
        with_probe.close()

    offset = done
    block = []
    for row, future in prefetch(model, rows[done:], INPUT):
        if stopped:
            break
        start = time.monotonic()
        try:
            try:
                item = future.result()
            except OSError as error:
                if error.errno not in (errno.ENOENT, errno.ESTALE, errno.EAGAIN):
                    raise
                time.sleep(0.5)
                item = prepare(model, row, INPUT)
            label = generate(model, row, item)
        except (OSError, ValueError) as error:
            if isinstance(error, OSError) and error.errno in (errno.ESTALE, errno.EAGAIN):
                raise
            label = {'token': row['token'], 'error': str(error), 'error_type': type(error).__name__}
            failed += 1
        else:
            validate_label(label, row)
        elapsed = time.monotonic() - start
        label['seconds'] = elapsed
        seconds += elapsed
        measured += 1
        block.append(label)
        done += 1
        if len(block) == COMMIT_SIZE or done == len(rows) or stopped:
            write(chunks / f'{offset:06d}.json', block)
            offset = done
            block = []
            publish('RUNNING')
    if block:
        write(chunks / f'{offset:06d}.json', block)
    publish('ALL_ATTEMPTED' if done == len(rows) else 'INTERRUPTED')
    return 0 if done == len(rows) else 143


def launch_ranks(number, devices, attempt, total):
    sys.path.insert(0, str(POOL))
    from poollib.monitor import progress

    ranks = []
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    progress(0, total, 'tune-load-and-parity')
    try:
        for rank, device in enumerate(devices):
            if stopped:
                raise SystemExit(143)
            cache = attempt / f'cache-{rank:02d}'
            cache.mkdir()
            env = os.environ | {'CUDA_VISIBLE_DEVICES': device, 'XDG_CACHE_HOME': str(cache)}
            argv = [sys.executable, '-B', '-u', __file__, 'rank', str(number), str(rank), str(attempt)]
            with (attempt / f'rank-{rank:02d}.log').open('wb') as log:
                ranks.append(subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT))
        last = 0
        ready = False
        while not stopped:
            codes = [rank.poll() for rank in ranks]
            errors = {rank: code for rank, code in enumerate(codes) if code not in (None, 0)}
            if errors:
                raise RuntimeError(f'TUNE shard {number} failed ranks {errors}. Logs: {attempt}')
            stats = [optional_json(attempt / f'rank-{rank:02d}.json') for rank in range(LANES)]
            count = sum(s.get('attempted', 0) for s in stats)
            last = max(last, count)
            ready |= all(s.get('status') in ('RUNNING', 'ALL_ATTEMPTED') for s in stats)
            progress(last, total, 'tune-committed' if ready else 'tune-load-and-parity')
            write(attempt / 'progress.json', {
                'time': utc_now(), 'total': total, 'attempted': last,
                'failed': sum(s.get('failed', 0) for s in stats),
                'rank_seconds_per_sample': [s.get('seconds_per_sample') for s in stats],
            })
            if all(code == 0 for code in codes):
                if count != total or not all(s.get('status') == 'ALL_ATTEMPTED' for s in stats):
                    raise ValueError(f'TUNE shard {number} missing committed rows or exit receipts')
                return
            time.sleep(5)
        raise SystemExit(143)
    finally:
        for rank in ranks:
            if rank.poll() is None:
                rank.terminate()
        deadline = time.monotonic() + 25
        for rank in ranks:
            try:
                rank.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                rank.kill()
                rank.wait()


def run_shard(number):
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if not all(devices) or len(devices) != LANES or len(set(devices)) != LANES:
        raise ValueError(f'TUNE expected 16 distinct devices, received {devices}')
    scope = check_scope()
    lanes = read_shard(scope, number)
    total = sum(map(len, lanes))
    root = shard_dir(number)
    task_id = os.environ['COMPUTE_POOL_TASK']
    attempt = root / 'attempts' / task_id
    attempt.mkdir(parents=True, exist_ok=False)
    with (root / 'lease.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch_ranks(number, devices, attempt, total)
        failed = sum('error' in label for rank, rows in enumerate(lanes)
                     for block in lane_labels(number, rank, rows) for label in block)
        write(root / 'ACCEPTED.json', {
            'status': 'PASS' if not failed else 'COMPLETE_WITH_FAILURES', 'time': utc_now(),
            'task_id': task_id, 'node': os.environ['COMPUTE_POOL_NODE'], 'shard': number,
            'total': total, 'labeled': total - failed, 'failed': failed, 'devices': LANES,
            'manifest_sha256': scope['shards'][number - 1]['sha256'],
        })


def accept():
    import json

    scope = check_scope()
    roster = {row['token']: row for row in read(RUN / 'manifest.json')}
    gaps = {row['token'] for row in read(RUN / 'missing-input.json')}
    seen = set()
    failed = []
    fields = Counter()
    attempts = Counter()
    receipts = []

    def consume(label):
        token = label['token']
        if token in seen or token in gaps or token not in roster:
            raise ValueError(f'TUNE invalid or duplicate token {token}')
        seen.add(token)
        if 'error' in label:
            failed.append(label)
            return False
        validate_label(label, roster[token])
        fields.update(key for key, value in label['coc'].items() if value)
        attempts[label['generation_attempts']] += 1
        return True

    def rows_to_publish():
        with (RUN / 'reused-labels.jsonl').open() as stream:
            for label in map(json.loads, stream):
                if consume(label):
                    yield label
        for number in SHARDS:
            lanes = read_shard(scope, number)
            rec = read(shard_dir(number) / 'ACCEPTED.json')
            pool = read(QUEUE / 'results' / f"{rec['task_id']}.json")
            if (pool['status'] != 'COMPLETE' or pool['returncode'] != 0 or rec['shard'] != number
                    or rec['status'] not in ('PASS', 'COMPLETE_WITH_FAILURES')
                    or rec['devices'] != LANES or rec['manifest_sha256'] != scope['shards'][number-1]['sha256']
                    or rec['total'] != sum(map(len, lanes))):
                raise ValueError(f'TUNE shard {number} receipt is inconsistent')
            before = len(failed)
            for rank, rows in enumerate(lanes):
                for block in lane_labels(number, rank, rows):
                    for label in block:
                        if consume(label):
                            yield label
            if len(failed) - before != rec['failed'] or rec['labeled'] + rec['failed'] != rec['total']:
                raise ValueError(f'TUNE shard {number} failure count differs from receipts')
            receipts.append(rec)
        if seen | gaps != roster.keys():
            raise ValueError('TUNE archive does not cover full frozen membership')

    archive = RUN / 'tune-labels.jsonl'
    write_jsonl(archive, rows_to_publish())
    write(RUN / 'failed-labels.json', failed)
    result = {
        'status': 'COMPLETE_WITH_FAILURES' if failed else 'PASS', 'verified_utc': utc_now(),
        'split': 'TUNE', 'total': len(roster), 'labeled': len(seen) - len(failed), 'failed': len(failed),
        'missing_input': len(gaps), 'reused': scope['reused'], 'fields_nonempty': dict(fields),
        'generation_attempts': dict(attempts), 'archive_sha256': digest(archive), 'shards': receipts,
    }
    write(RUN / 'ACCEPTED.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def submit():
    scope = prepare_scope()
    scripts = ['tune_autolabel.py', 'run-tune-autolabel.sh', 'annotate_prefetch.py', 'annotate.py',
               'train_autolabel.py', 'dlc_train_autolabel.py', 'prepare.py', 'environment.sh']
    release = RUN / 'release.json'
    tasks = []
    for part in scope['shards']:
        n = part['shard']
        task_id = f'{GROUP}-{n:02d}'
        entry = '{workspace}/' + str((TASK / 'code/run-tune-autolabel.sh').relative_to(TASK.parents[1]))
        argv = ['/bin/bash', entry, 'shard', str(n)]
        spec = QUEUE / 'tasks' / f'{task_id}.json'
        if spec.is_file():
            record = read(spec)
            if record['id'] != task_id or record['argv'] != argv or record['group'] != GROUP:
                raise ValueError(f'Unexpected existing task specification for {task_id}')
        else:
            cmd = [POOL / 'bin/pool', 'submit', '--id', task_id, '--group', GROUP, '--gpus', '16',
                   '--cpus', '64', '--mem-gb', '320', '--priority', '100', '--label', 'mode=production',
                   '--stall-seconds', '1800', '--require-status', f'{release}=READY',
                   '--require-path', '/mnt/LLM_weight/alpamayo2/model.safetensors.index.json',
                   '--require-path', '/mnt/data/navsim/trainval_sensor_blobs/trainval',
                   '--require-path', TASK / 'work/ppu-runtime/bin/python']
            for name in scripts:
                cmd.extend(['--code', TASK / 'code' / name])
            subprocess.run(cmd + ['--'] + argv, check=True, stdout=subprocess.DEVNULL)
        tasks.append({'task_id': task_id, 'shard': n, 'total': part['total']})
    write(RUN / 'submitted.json', {
        'status': 'SUBMITTED', 'time': utc_now(), 'group': GROUP, 'gpus_per_shard': LANES,
        'priority': 100, 'tasks': tasks, 'scope_sha256': digest(RUN / 'scope.json'),
    })
    write(release, {'status': 'READY', 'time': utc_now(), 'scope_sha256': digest(RUN / 'scope.json')})
    print(f"Frozen TUNE: {scope['total']} total, {scope['missing_input']} missing, {scope['reused']} reused"
          f", {scope['pending']} submitted in {[t['total'] for t in tasks]}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'submit', 'watch', 'accept', 'shard', 'rank'))
    p.add_argument('number', type=int, nargs='?', choices=SHARDS)
    p.add_argument('rank', type=int, nargs='?', choices=range(LANES))
    p.add_argument('attempt', type=Path, nargs='?')
    args = p.parse_args()
    if args.action == 'watch':
        from watch_dlc_train_autolabel import watch
        return watch(RUN, shard_dir, accept)
    if args.action == 'prepare':
        prepare_scope()
    elif args.action == 'submit':
        submit()
    elif args.action == 'accept':
        accept()
    elif args.action == 'shard':
        run_shard(args.number)
    else:
        return run_rank(args.number, args.rank, args.attempt)


if __name__ == '__main__':
    raise SystemExit(main())
