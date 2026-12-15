"""Freeze, run, and verify the common NAVTRAIN TRAIN on a single DSW card."""
import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import errno
import fcntl
from hashlib import file_digest, sha256
from itertools import chain
import json
import os
from pathlib import Path
import signal
from statistics import mean
import time

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK / 'work/train-full-autolabel'
INPUT = TASK / 'work/input'
PAIR = TASK / 'work/autovla-coc-comparison'
STAGE_ONE = TASK / 'work/dsw-label-validated'
EDGE_TRAIN = TASK.parent.parent / 'Alpamayo/1210-edge-navsim-llm-only/stage2/data/train-coc.json'
MODEL = Path(os.environ.get('SUPER_MODEL', '/mnt/LLM_weight/alpamayo2'))
FIELDS = {
    'critical_components_analysis', 'ego_vehicle_motion_analysis',
    'trajectory_analysis', 'chain_of_causation',
}
MARKERS = ('token', 'split', 'session', 'log_name', 'frame_index', 'status', 'trajectory_source')
COMMIT_SIZE = 8


def utc_now(seconds=None):
    return datetime.fromtimestamp(time.time() if seconds is None else seconds, tz=timezone.utc).isoformat(timespec='seconds')


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def execution_identity():
    files = (
        TASK / 'code/annotate.py',
        TASK / 'code/prepare.py',
        TASK / 'code/environment.sh',
        TASK / 'work/alpamayo2/src/alpamayo2_super/text_tasks.py',
        MODEL / 'config.json',
        MODEL / 'model.safetensors.index.json',
    )
    return {
        'model_path': str(MODEL.resolve()),
        'sha256': {str(path): digest(path) for path in files},
    }


def write_jsonl(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def validate_label(label, row):
    if any(label[key] != row[key] for key in MARKERS):
        raise ValueError(f"Label metadata differs from manifest for {row['token']}")
    coc = label['coc']
    condition = label['conditioning']
    if (set(coc) != FIELDS or not coc['chain_of_causation'] or not label['raw_text']
            or condition['camera_frame_count'] != 4 or condition['future_camera_frames_consumed']
            or condition['future_trajectory_steps'] != 64 or condition['history_trajectory_steps'] != 16
            or condition['future_trajectory_time_range_s'] != [0.1, 6.4]
            or label['camera_ids'] != [0, 1, 2, 3, 5, 6]
            or len(label['camera_paths_by_frame']) != 4
            or any(len(paths) != 6 or not all(paths) for paths in label['camera_paths_by_frame'])):
        raise ValueError(f"Invalid official annotation or input evidence for {row['token']}")
    base_seed = int.from_bytes(sha256(row['token'].encode()).digest()[:4], 'big')
    attempts = label['generation_attempts']
    if not 1 <= attempts <= 3 or label['seed'] != base_seed + attempts - 1:
        raise ValueError(f"Unexpected sampling seed for {row['token']}")


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / 'scope.json').exists():
        raise ValueError('The training annotation scope is already frozen')
    edge = set(read(EDGE_TRAIN))
    source = read(INPUT / 'manifest.json')
    train = {row['token']: row for row in source if row['split'] == 'TRAIN'}
    raw_scope = sorted((train[token] for token in edge & train.keys()),
                       key=lambda row: (row['log_name'], row['frame_index'], row['token']))
    if len(edge) != 84225 or len(raw_scope) != len(edge) or len(train) != 85813:
        raise ValueError('Train membership changed since the paired study')
    by_token = {row['token']: row for row in raw_scope}
    pair_receipt = read(PAIR / 'comparison-600.json')
    pair_path = PAIR / 'paired-labels-600.jsonl'
    if (pair_receipt['status'] != 'PASS' or pair_receipt['cases'] != 600
            or digest(pair_path) != pair_receipt['paired_label_sha256']):
        raise ValueError('The accepted 600-label archive failed its integrity check')
    reused = {}
    reuse_paths = {}
    with pair_path.open() as stream:
        for pair in map(json.loads, stream):
            token = pair['token']
            label = pair['super']
            row = by_token[token]
            if token in reused or row['status'] != 'ready':
                raise ValueError(f'Invalid reuse token {token}')
            validate_label(label, row)
            reused[token] = label | {'reused_from': 'paired-600'}
    if len(reused) != 600:
        raise ValueError('The accepted paired set must contain 600 distinct ready labels')
    reuse_paths[str(pair_path)] = digest(pair_path)
    if read(STAGE_ONE / 'rank-00-receipt.json')['status'] == 'PASS':
        for path in STAGE_ONE.glob('rank-00-*.json'):
            if path.stem.endswith(('-errors', '-receipt')):
                continue
            for label in read(path):
                token = label['token']
                if token in by_token and token not in reused and by_token[token]['status'] == 'ready':
                    validate_label(label, by_token[token])
                    reused[token] = label | {'reused_from': 'accepted-dsw-smoke'}
                    reuse_paths[str(path)] = digest(path)
    gaps = [row for row in raw_scope if row['status'] != 'ready']
    pending = [row for row in raw_scope if row['status'] == 'ready' and row['token'] not in reused]
    model_record = read(TASK / 'records/model-identity.json')
    if str(MODEL.resolve()) != str(Path(model_record['path']).resolve()):
        raise ValueError('The checkpoint path differs from the accepted published Super')
    for shard in model_record['shards']:
        if (MODEL / shard['path']).stat().st_size != shard['bytes']:
            raise ValueError(f"Model shard size differs for {shard['path']}")
    write(ROOT / 'manifest.json', raw_scope)
    write(ROOT / 'pending.json', pending)
    write(ROOT / 'missing-input.json', gaps)
    write_jsonl(ROOT / 'reused-labels.jsonl', reused.values())
    scope = {
        'status': 'FROZEN', 'created_utc': utc_now(), 'dataset': 'NAVTRAIN', 'split': 'TRAIN',
        'membership': 'common LoopVLA and 1210-edge-navsim-llm-only training cohort',
        'total': len(raw_scope), 'ready': len(raw_scope) - len(gaps), 'missing_input': len(gaps),
        'reused': len(reused), 'new_pending': len(pending),
        'reuse_sources': dict(Counter(label['reused_from'] for label in reused.values())),
        'wider_loopvla_train': len(train), 'wider_train_outside_scope': len(train) - len(raw_scope),
        'wider_train_outside_scope_status': dict(Counter(
            row['status'] for token, row in train.items() if token not in by_token
        )),
        'trajectory_sources': dict(Counter(row['trajectory_source'] for row in raw_scope if row['status'] == 'ready')),
        'logs': len({row['log_name'] for row in raw_scope}),
        'input_manifest_sha256': digest(INPUT / 'manifest.json'),
        'edge_train_sha256': digest(EDGE_TRAIN),
        'reused_source_sha256': reuse_paths, 'identity': execution_identity(),
        'sha256': {name: digest(ROOT / name) for name in
                   ('manifest.json', 'pending.json', 'missing-input.json', 'reused-labels.jsonl')},
        'accelerator': 'DSW single PPU-ZW810E',
        'precision': 'BF16/SDPA', 'history_frames': 4, 'future_seconds': 6.4,
        'sampling': {'temperature': 0.6, 'top_p': 0.98, 'max_new_tokens': 1024, 'attempts': 3},
    }
    (ROOT / 'chunks').mkdir(exist_ok=True)
    write(ROOT / 'scope.json', scope)
    print(json.dumps({key: scope[key] for key in ('total', 'ready', 'missing_input',
                                                 'reused', 'new_pending', 'reuse_sources')}, ensure_ascii=False))


def frozen():
    scope = read(ROOT / 'scope.json')
    if scope['identity'] != execution_identity() or scope['input_manifest_sha256'] != digest(INPUT / 'manifest.json'):
        raise ValueError('The frozen inference recipe or source input manifest changed')
    for name, expected in scope['sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'The frozen input {name} changed')
    return scope, read(ROOT / 'pending.json')


def committed_chunks(pending, chunks=None):
    if chunks is None:
        chunks = ROOT / 'chunks'
    offset = 0
    for path in sorted(chunks.glob('[0-9]*.json')):
        if path.stem != f'{offset:06d}':
            raise ValueError(f'Noncontiguous checkpoint at {path}')
        rows = read(path)
        if (not 1 <= len(rows) <= COMMIT_SIZE or offset + len(rows) > len(pending)
                or [row['token'] for row in rows] != [item['token'] for item in pending[offset:offset + len(rows)]]):
            raise ValueError(f'Corrupt checkpoint at {path}')
        offset += len(rows)
        yield rows


def write_progress(scope, done, errors, recent, status, last_token=None):
    step_seconds = mean(recent) if recent else None
    remaining = scope['new_pending'] - done
    write(ROOT / 'progress.json', {
        'status': status, 'updated_utc': utc_now(), 'labeled': scope['reused'] + done - sum(errors.values()),
        'reused': scope['reused'], 'total': scope['total'], 'ready': scope['ready'],
        'missing_input': scope['missing_input'], 'new_attempted': done, 'new_required': scope['new_pending'],
        'new_remaining': remaining, 'failed': sum(errors.values()), 'errors_by_type': dict(errors),
        'last_token': last_token, 'recent_samples': len(recent),
        'seconds_per_sample': round(step_seconds, 3) if step_seconds is not None else None,
        'labels_per_hour': round(3600 / step_seconds, 1) if step_seconds is not None else None,
        'eta_utc': utc_now(time.time() + remaining * step_seconds) if step_seconds is not None else None,
    })


def run_labels(pending, chunks, load_model, notify, retry_io=False):
    import annotate

    def generate(row):
        delays = (0, 0.5, 2) if retry_io else (0,)
        for attempt, delay in enumerate(delays, 1):
            if delay:
                time.sleep(delay)
            try:
                return annotate.label(model, row, INPUT)
            except OSError as error:
                if attempt == len(delays) or error.errno not in (errno.ESTALE, errno.ENOENT, errno.EAGAIN):
                    raise

    recent = deque(maxlen=120)
    errors = Counter()
    done = 0
    last = None
    for block in committed_chunks(pending, chunks):
        done += len(block)
        last = block[-1]['token']
        for row in block:
            recent.append(row['seconds'])
            if 'error' in row:
                errors[row['error_type']] += 1
    if done == len(pending):
        notify(done, errors, recent, 'ALL_ATTEMPTED', last)
        return 0

    interrupted = False

    def stop(*_):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    notify(done, errors, recent, 'LOADING_MODEL', last)
    model_started = time.monotonic()
    model = load_model()
    print(f'{utc_now()} Super model loaded in {time.monotonic() - model_started:.1f} seconds', flush=True)
    offset = done
    block = []
    for row in pending[done:]:
        if interrupted:
            break
        tick = time.monotonic()
        try:
            label = generate(row)
        except (OSError, ValueError) as exc:
            if retry_io and isinstance(exc, OSError) and exc.errno in (errno.ESTALE, errno.EAGAIN):
                raise
            label = {'token': row['token'], 'error': str(exc), 'error_type': type(exc).__name__}
            errors[label['error_type']] += 1
        else:
            validate_label(label, row)
        label['seconds'] = time.monotonic() - tick
        block.append(label)
        recent.append(label['seconds'])
        done += 1
        last = row['token']
        if len(block) == COMMIT_SIZE or done == len(pending) or interrupted:
            write(chunks / f'{offset:06d}.json', block)
            block = []
            offset = done
            notify(done, errors, recent, 'RUNNING', last)
            if done <= 32 or done % 120 == 0 or 'error' in label:
                print(f'{utc_now()} {done}/{len(pending)} attempted, {sum(errors.values())} errors', flush=True)
    if block:
        write(chunks / f'{offset:06d}.json', block)
    notify(done, errors, recent, 'ALL_ATTEMPTED' if done == len(pending) else 'INTERRUPTED', last)
    return 0 if done == len(pending) else 143


def run_worker():
    import torch
    from annotate import load_model

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f'Expected exactly one accelerator, saw {torch.cuda.device_count()}')
    torch.set_num_threads(1)
    scope, pending = frozen()

    def notify(done, errors, recent, status, last):
        write_progress(scope, done, errors, recent, status, last)

    return run_labels(pending, ROOT / 'chunks', load_model, notify)


def worker():
    with (ROOT / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_worker()


def verify(extra=(), dlc_receipts=()):
    scope, pending = frozen()
    roster = {row['token']: row for row in read(ROOT / 'manifest.json')}
    gaps = {row['token'] for row in read(ROOT / 'missing-input.json')}
    fields = Counter()
    attempts = Counter()
    failed = []
    seen = set()
    accepted_count = 0

    def verify_rows():
        with (ROOT / 'reused-labels.jsonl').open() as stream:
            for row in map(json.loads, stream):
                yield validate(row)
        for block in chain(committed_chunks(pending), extra):
            for row in block:
                if 'error' in row:
                    if row['token'] in seen:
                        raise ValueError(f"Duplicate failure for {row['token']}")
                    seen.add(row['token'])
                    failed.append(row)
                else:
                    yield validate(row)
        if set(roster) != seen | gaps or seen & gaps:
            raise ValueError('The results have not covered the frozen scope')

    def validate(row):
        nonlocal accepted_count
        if row['token'] in seen:
            raise ValueError(f"Duplicate label {row['token']}")
        validate_label(row, roster[row['token']])
        seen.add(row['token'])
        fields.update(key for key, value in row['coc'].items() if value)
        attempts[row['generation_attempts']] += 1
        accepted_count += 1
        return row

    archive = ROOT / 'train-labels.jsonl'
    write_jsonl(archive, verify_rows())
    write(ROOT / 'failed-labels.json', failed)
    result = {
        'status': 'COMPLETE_WITH_FAILURES' if failed else 'PASS', 'verified_utc': utc_now(),
        'total': scope['total'], 'labeled': accepted_count, 'missing_input': len(gaps), 'failed': len(failed),
        'reused': scope['reused'], 'new_labeled': accepted_count - scope['reused'], 'fields_nonempty': dict(fields),
        'generation_attempts': dict(attempts), 'manifest_sha256': scope['sha256']['manifest.json'],
        'archive_sha256': digest(archive),
    }
    if dlc_receipts:
        result['dlc_shards'] = dlc_receipts
    write(ROOT / 'ACCEPTED.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('prepare', 'worker', 'verify'))
    mode = cli.parse_args().mode
    if mode == 'prepare':
        prepare()
    elif mode == 'verify':
        verify()
    else:
        raise SystemExit(worker())
