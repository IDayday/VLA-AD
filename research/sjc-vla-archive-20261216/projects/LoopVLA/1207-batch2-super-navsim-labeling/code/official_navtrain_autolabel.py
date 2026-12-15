"""Backfill missing Super labels for the official NAVSIM train/val release."""
import argparse
from collections import Counter
import errno
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from dlc_train_autolabel import COMPARE, LANES, POOL, optional_json, spread
from train_autolabel import (
    COMMIT_SIZE, INPUT, ROOT as TRAIN, TASK, committed_chunks, digest,
    execution_identity, read, utc_now, validate_label, write, write_jsonl,
)

PROJECT = TASK.parents[1]
RUN = TASK / 'work/official-navtrain-autolabel'
TUNE = TASK / 'work/tune-full-autolabel'
LOG_SPLIT = (PROJECT / 'ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2/navsim/planning/'
             'script/config/training/default_train_val_test_log_split.yaml')
SCENES = TASK / 'configs/navtrain-official.yaml'
LOG_SHA = '3c2182f5ed60442710f34d8ce6bab5b4eae9a38ae5ac3f5615e470aa4c6cd150'
GROUP = 'loopvla-b2-super-official-navtrain'
JOB = GROUP + '-backfill'
QUEUE = POOL / 'pools/main'
RETRY_OFFSET = 3


def official_scope():
    if digest(LOG_SPLIT) != LOG_SHA:
        raise ValueError('Official v1.1/v2.2 log split checksum mismatch')
    sets = {}
    for line in LOG_SPLIT.read_text().splitlines():
        if match := re.fullmatch(r'([a-z_]+):\s*', line):
            key = match[1]
            sets[key] = set()
        elif match := re.fullmatch(r'\s+-\s+([^#]+?)\s*', line):
            sets[key].add(match[1])
    train, val, test = (sets[key] for key in ('train_logs', 'val_logs', 'test_logs'))
    if train & val or (train | val) & test:
        raise ValueError('Official log memberships overlap')
    by_token = {}
    split = {}
    for row in read(INPUT / 'manifest.json'):
        log = row['log_name']
        if log not in train | val:
            raise ValueError(f'NAVTRAIN log {log} is outside the official training and validation lists')
        token = row['token']
        if token in by_token:
            raise ValueError(f'Duplicate NAVTRAIN token {token}')
        by_token[token] = row
        split[token] = 'train' if log in train else 'val'
    official = {token.decode() for token in re.findall(rb"'([a-f0-9]{16})'", SCENES.read_bytes())}
    if official != by_token.keys() or Counter(split.values()) != {'train': 85109, 'val': 18179}:
        raise ValueError('Official NAVTRAIN membership differs from the expected split')
    return by_token, split


def archived_results():
    for folder, name in ((TRAIN, 'train-labels.jsonl'), (TUNE, 'tune-labels.jsonl')):
        receipt = read(folder / 'ACCEPTED.json')
        archive = folder / name
        if digest(archive) != receipt['archive_sha256']:
            raise ValueError(f'Original accepted archive changed: {archive}')
        with archive.open() as stream:
            for line in stream:
                yield False, json.loads(line)
        for record in read(folder / 'failed-labels.json'):
            yield True, record


def freeze():
    RUN.mkdir(exist_ok=True)
    path = RUN / 'scope.json'
    if path.is_file():
        return check_scope()
    by_token, split = official_scope()
    seen = set()
    failed = {}
    counts = {'train': Counter(), 'val': Counter()}
    for is_failure, record in archived_results():
        token = record['token']
        row = by_token[token]
        if token in seen or row['status'] != 'ready':
            raise ValueError(f'Unexpected original label membership {token}')
        seen.add(token)
        entry = counts[split[token]]
        if is_failure:
            failed[token] = record
            entry['previous_failure'] += 1
        else:
            validate_label(record, row)
            entry['reuse'] += 1
    pending = []
    for row in by_token.values():
        t = row['token']
        retry = t in failed
        if row['status'] != 'ready':
            counts[split[t]]['missing_input'] += 1
        elif t not in seen or retry:
            if not retry:
                counts[split[t]]['first_attempt'] += 1
            pending.append(row | {'retry_previous': retry})
    expected = {
        'train': {'reuse': 83751, 'first_attempt': 1206, 'previous_failure': 9, 'missing_input': 143},
        'val': {'reuse': 17896, 'first_attempt': 268, 'previous_failure': 5, 'missing_input': 10},
    }
    if counts != expected or len(pending) != 1488:
        raise ValueError(f'Backfill counts differ from the approved scope: {counts}')
    pending.sort(key=lambda row: (row['log_name'], row['frame_index'], row['token']))
    refs = TRAIN / 'dlc-handover/parity-reference.json'
    if digest(refs) != read(TRAIN / 'dlc-handover/checkpoint.json')['parity_sha256']:
        raise ValueError('Validated parity reference changed')
    identity = execution_identity()
    if identity != read(TRAIN / 'scope.json')['identity']:
        raise ValueError('Published Super model or official labeling code changed')
    write(RUN / 'lanes.json', spread(pending, LANES))
    write(RUN / 'previous-failures.json', failed)
    data = {
        'status': 'FROZEN', 'time': utc_now(), 'total': len(by_token), 'pending': len(pending), 'counts': counts,
        'model': identity, 'input_manifest_sha256': digest(INPUT / 'manifest.json'),
        'official_scene_filter_sha256': digest(SCENES), 'official_log_split_sha256': LOG_SHA,
        'reference_sha256': digest(refs), 'lanes_sha256': digest(RUN / 'lanes.json'),
        'previous_failures_sha256': digest(RUN / 'previous-failures.json'),
    }
    write(path, data)
    return data


def check_scope():
    scope = read(RUN / 'scope.json')
    if (scope['status'] != 'FROZEN' or scope['model'] != execution_identity()
            or scope['input_manifest_sha256'] != digest(INPUT / 'manifest.json')
            or scope['official_scene_filter_sha256'] != digest(SCENES)
            or scope['official_log_split_sha256'] != digest(LOG_SPLIT)
            or scope['lanes_sha256'] != digest(RUN / 'lanes.json')
            or scope['previous_failures_sha256'] != digest(RUN / 'previous-failures.json')):
        raise ValueError('Frozen official NAVTRAIN input or recipe changed')
    return scope


def retry_label(model, row, prepared):
    """Use the next three token-derived seeds after the three historical attempts."""
    import torch
    from annotate import CAMERAS, helper, text_tasks

    inputs, conditioning, paths, _ = prepared
    inputs = helper.to_device(inputs, 'cuda:0')
    seed = int.from_bytes(sha256(row['token'].encode()).digest()[:4], 'big') + RETRY_OFFSET
    errors = []
    for attempt in range(3):
        torch.manual_seed(seed + attempt)
        try:
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                generation = text_tasks.generate_text(model, inputs, top_p=0.98, temperature=0.6, max_new_tokens=1024)
            coc = generation['cot_auto_labeling_json'][0]
            if not coc.get('chain_of_causation'):
                raise ValueError('Auto-labeling response has no causal trace')
        except ValueError as error:
            errors.append(str(error))
            continue
        return row | {
            'coc': coc, 'raw_text': generation['cot_auto_labeling'][0], 'seed': seed + attempt,
            'generation_attempts': attempt + 1, 'seed_offset': RETRY_OFFSET,
            'conditioning': conditioning, 'camera_ids': list(CAMERAS), 'camera_paths_by_frame': paths,
        }
    raise ValueError(f"{row['token']}: {errors}")


def validate_backfill(label, row):
    expected = RETRY_OFFSET if row['retry_previous'] else 0
    if label.get('seed_offset', 0) != expected:
        raise ValueError(f"Unexpected retry seed offset for {row['token']}")
    validate_label(label | {'seed': label['seed'] - expected}, row)


def chunks(rank):
    return RUN / f'rank-{rank:02d}' / 'chunks'


def run_rank(rank, attempt):
    import torch
    from annotate import load_model
    from annotate_prefetch import generate, prefetch, prepare

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'PPU-ZW810E':
        raise RuntimeError('Expected one allocated PPU-ZW810E per rank')
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    rows = read(RUN / 'lanes.json')[rank]
    directory = chunks(rank)
    directory.mkdir(parents=True, exist_ok=True)
    done = failed = 0
    for block in committed_chunks(rows, directory):
        done += len(block)
        failed += sum('error' in record for record in block)

    def publish(status):
        write(attempt / f'rank-{rank:02d}.json', {
            'time': utc_now(), 'status': status, 'attempted': done, 'failed': failed, 'total': len(rows),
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
    publish('LOADING')
    time.sleep(0.4 * rank)
    model = load_model()
    reference = TRAIN / 'dlc-handover/parity-reference.json'
    if digest(reference) != read(RUN / 'scope.json')['reference_sha256']:
        raise ValueError('Parity fixtures changed')
    probe = read(reference)[rank]
    label = generate(model, probe['row'], prepare(model, probe['row'], INPUT))
    validate_label(label, probe['row'])
    actual = {key: label[key] for key in COMPARE}
    parity = actual == probe['label']
    write(attempt / f'rank-{rank:02d}-parity.json', {
        'status': 'PASS' if parity else 'MISMATCH', 'token': probe['row']['token'],
        **({} if parity else {'reference': probe['label'], 'actual': actual}),
    })
    if not parity:
        raise ValueError(f"Fresh-model replay differs for {probe['row']['token']}")

    offset = done
    block = []
    for row, future in prefetch(model, rows[done:], INPUT):
        if stopped:
            break
        tick = time.monotonic()
        try:
            try:
                payload = future.result()
            except OSError as error:
                if error.errno not in (errno.ESTALE, errno.ENOENT, errno.EAGAIN):
                    raise
                time.sleep(0.5)
                payload = prepare(model, row, INPUT)
            generate_row = retry_label if row['retry_previous'] else generate
            label = generate_row(model, row, payload)
        except (OSError, ValueError) as error:
            if isinstance(error, OSError) and error.errno in (errno.ESTALE, errno.EAGAIN):
                raise
            label = {'token': row['token'], 'error': str(error), 'error_type': type(error).__name__}
            failed += 1
        else:
            validate_backfill(label, row)
        label['seconds'] = time.monotonic() - tick
        done += 1
        block.append(label)
        if len(block) == COMMIT_SIZE or done == len(rows) or stopped:
            write(directory / f'{offset:06d}.json', block)
            offset = done
            block = []
            publish('RUNNING')
    if block:
        write(directory / f'{offset:06d}.json', block)
    publish('ALL_ATTEMPTED' if done == len(rows) else 'INTERRUPTED')
    return 0 if done == len(rows) else 143


def collect():
    for rank, lane in enumerate(read(RUN / 'lanes.json')):
        offset = 0
        for block in committed_chunks(lane, chunks(rank)):
            for label, row in zip(block, lane[offset:offset + len(block)], strict=True):
                if 'error' not in label:
                    validate_backfill(label, row)
                yield label
            offset += len(block)
        if offset != len(lane):
            raise ValueError(f'Incomplete rank {rank}: {offset}/{len(lane)}')


def launch(devices, attempt, total):
    sys.path.insert(0, str(POOL))
    from poollib.monitor import progress

    children = []
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    progress(0, total, 'load-and-reference')
    try:
        for rank, device in enumerate(devices):
            if stopped:
                raise SystemExit(143)
            cache = attempt / f'cache-{rank:02d}'
            cache.mkdir()
            env = os.environ | {'CUDA_VISIBLE_DEVICES': device, 'XDG_CACHE_HOME': str(cache)}
            cmd = [sys.executable, '-B', '-u', __file__, 'rank', str(rank), str(attempt)]
            with (attempt / f'rank-{rank:02d}.log').open('wb') as file:
                children.append(subprocess.Popen(cmd, env=env, stdout=file, stderr=subprocess.STDOUT))
        last = 0
        ready = False
        while not stopped:
            status = [child.poll() for child in children]
            bad = {rank: code for rank, code in enumerate(status) if code not in (None, 0)}
            if bad:
                raise RuntimeError(f'Failed backfill ranks {bad}, see {attempt}')
            states = [optional_json(attempt / f'rank-{i:02d}.json') for i in range(LANES)]
            attempted = sum(state.get('attempted', 0) for state in states)
            last = max(last, attempted)
            ready |= all(state.get('status') in ('RUNNING', 'ALL_ATTEMPTED') for state in states)
            progress(last, total, 'official-backfill' if ready else 'load-and-reference')
            write(attempt / 'progress.json', {
                'time': utc_now(), 'attempted': last, 'total': total,
                'failed': sum(state.get('failed', 0) for state in states),
            })
            if all(code == 0 for code in status):
                if attempted != total or not all(state.get('status') == 'ALL_ATTEMPTED' for state in states):
                    raise ValueError('Ranks exited without completing all frozen tokens')
                return
            time.sleep(5)
        raise SystemExit(143)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        deadline = time.monotonic() + 25
        for child in children:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def run():
    scope = check_scope()
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if not all(devices) or len(devices) != LANES or len(set(devices)) != LANES:
        raise ValueError('Expected a single allocation of 16 distinct cards')
    task = os.environ['COMPUTE_POOL_TASK']
    attempt = RUN / 'attempts' / task
    attempt.mkdir(parents=True, exist_ok=False)
    with (RUN / 'lease.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(devices, attempt, scope['pending'])
        records = list(collect())
        if len(records) != scope['pending']:
            raise ValueError('Backfill result count changed')
        output = RUN / 'backfill.jsonl'
        write_jsonl(output, records)
        failures = sum('error' in record for record in records)
        result = {
            'status': 'COMPLETE_WITH_FAILURES' if failures else 'PASS',
            'time': utc_now(), 'task_id': task, 'node': os.environ['COMPUTE_POOL_NODE'],
            'total': len(records), 'labeled': len(records) - failures, 'failed': failures,
            'archive_sha256': digest(output), 'scope_sha256': digest(RUN / 'scope.json'),
        }
        write(RUN / 'INFERENCE_ACCEPTED.json', result)
        print(json.dumps(result, ensure_ascii=False), flush=True)


def submit():
    scope = freeze()
    spec = QUEUE / 'tasks' / f'{JOB}.json'
    entry = '{workspace}/' + str((TASK / 'code/run-official-navtrain-autolabel.sh').relative_to(PROJECT))
    argv = ['/bin/bash', entry, 'run']
    if spec.is_file():
        record = read(spec)
        if record['id'] != JOB or record['group'] != GROUP or record['argv'] != argv:
            raise ValueError(f'Conflicting task ID {JOB}')
    else:
        cmd = [POOL / 'bin/pool', 'submit', '--id', JOB, '--group', GROUP, '--gpus', '16', '--cpus', '64',
               '--mem-gb', '320', '--priority', '100', '--label', 'mode=production', '--stall-seconds', '1800',
               '--require-status', f"{RUN/'scope.json'}=FROZEN",
               '--require-path', '/mnt/LLM_weight/alpamayo2/model.safetensors.index.json',
               '--require-path', '/mnt/data/navsim/trainval_sensor_blobs/trainval',
               '--require-path', TASK / 'work/ppu-runtime/bin/python']
        for name in ('official_navtrain_autolabel.py', 'run-official-navtrain-autolabel.sh', 'annotate.py',
                     'annotate_prefetch.py', 'train_autolabel.py', 'dlc_train_autolabel.py', 'prepare.py', 'environment.sh'):
            cmd.extend(['--code', TASK / 'code' / name])
        subprocess.run(cmd + ['--'] + argv, check=True, stdout=subprocess.DEVNULL)
    write(RUN / 'submitted.json', {
        'status': 'SUBMITTED', 'time': utc_now(), 'group': GROUP,
        'tasks': [{'task_id': JOB, 'shard': 1, 'total': scope['pending']}], 'gpus': LANES,
    })
    print(JOB, scope['pending'], scope['counts'], flush=True)


def watch():
    from watch_dlc_train_autolabel import scoped_state

    submitted = read(RUN / 'submitted.json')
    stale = 0
    while True:
        try:
            state = scoped_state(submitted)
            task = state['tasks'][0]
            attempt = RUN / 'attempts' / JOB
            progress = optional_json(attempt / 'progress.json')
            passes = sum(optional_json(path).get('status') == 'PASS'
                         for path in attempt.glob('rank-*-parity.json'))
            state.update(time=utc_now(), parity_pass=passes, label_progress=progress)
            write(RUN / 'public-watch-progress.json', state)
        except OSError as error:
            if error.errno != errno.ESTALE or stale >= 3:
                raise
            stale += 1
            time.sleep(2)
            continue
        stale = 0
        if state['alerts']:
            print(state, flush=True)
            return 2
        if state['all_complete']:
            print(read(RUN / 'INFERENCE_ACCEPTED.json'), flush=True)
            return 0
        time.sleep(45)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('submit', 'watch', 'run', 'rank'))
    parser.add_argument('rank', type=int, nargs='?', choices=range(LANES))
    parser.add_argument('attempt', type=Path, nargs='?')
    args = parser.parse_args()
    if args.action == 'submit':
        submit()
    elif args.action == 'watch':
        return watch()
    elif args.action == 'run':
        run()
    else:
        return run_rank(args.rank, args.attempt)


if __name__ == '__main__':
    raise SystemExit(main())
