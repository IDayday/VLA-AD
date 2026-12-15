"""Run one 16-device NAVTEST shard through the shared compute pool."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from full_navtest import ERRORS, MANIFEST, MODEL, PRED, RUN, SEED, TOTAL, check_prediction, read, utc
from prepare import TASK, write_json

HANDOVER = RUN / 'dlc-handover'
POOL = TASK.parents[1] / 'compute-pool'
GROUP = 'loopvla-b2-super-navtest'
LANES = 16


def shard_dir(number):
    return HANDOVER / f'shard-{number:02d}'


def load_manifest(number):
    data = read(HANDOVER / 'checkpoint.json')
    receipt = next(x for x in data['shards'] if x['number'] == number)
    path = shard_dir(number) / 'manifest.json'
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt['sha256']:
        raise ValueError(f'Immutable shard manifest changed: {path}')
    rows = read(path)
    if len(rows) != receipt['scenes'] or len({row['token'] for row in rows}) != len(rows):
        raise ValueError(f'Invalid scene count for {path}')
    return rows


def record_predictions(cases, model, processor, receipt):
    from concurrency_probe import prefetch
    from plan_probe import predict_case

    todo = []
    for case in cases:
        token = case['token']
        path = PRED / f'{token}.json'
        if path.is_file():
            check_prediction(read(path), token)
            (ERRORS / f'{token}.json').unlink(missing_ok=True)
        else:
            todo.append(case)
    initial = len(cases) - len(todo)
    done = initial
    start = time.monotonic()
    for case, future in prefetch(model, processor, todo):
        token = case['token']
        failure = ERRORS / f'{token}.json'
        for attempt in range(3):
            try:
                prepared = future.result() if attempt == 0 else None
                prediction = predict_case(model, processor, case, SEED, prepared=prepared)
                check_prediction(prediction, token)
                break
            except (OSError, ValueError) as error:
                if attempt == 2:
                    write_json(failure, {'token': token, 'seed': SEED, 'time': utc(), 'error': str(error)})
                    raise
                time.sleep(0.5 * (attempt + 1))
        write_json(PRED / f'{token}.json', prediction)
        failure.unlink(missing_ok=True)
        done += 1
        if done - initial == 1 or (done - initial) % 4 == 0:
            write_json(receipt, {'status': 'RUNNING', 'done': done, 'total': len(cases), 'time': utc()})
    write_json(receipt, {'status': 'PASS', 'done': done, 'total': len(cases), 'time': utc(),
                         'inference_seconds': time.monotonic() - start})


def run_device(number, rank, attempt):
    import torch
    from alpamayo2_super import helper
    from annotate import load_model
    from plan_probe import predict_case

    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'PPU-ZW810E':
        raise RuntimeError('Expected one allocated PPU-ZW810E on each inference process')
    torch.cuda.set_device(0)
    cases = load_manifest(number)[rank::LANES]
    probe = read(HANDOVER / 'parity-reference.json')[rank]
    time.sleep(0.4 * rank)
    model = load_model()
    processor = helper.get_processor(model.tokenizer, model.config)
    prediction = predict_case(model, processor, probe['case'], SEED)
    reference = probe['reference']
    token = probe['case']['token']
    check_prediction(prediction, token)
    check_prediction(reference, token)
    if prediction['plans'] != reference['plans'] or prediction['cot'] != reference['cot']:
        write_json(attempt / f'rank-{rank:02d}-parity-mismatch.json', {'reference': reference, 'actual': prediction})
        raise ValueError(f'Shard {number}, rank {rank}, {token} differs from the DSW reference')
    write_json(attempt / f'rank-{rank:02d}-parity.json', {'status': 'PASS', 'token': token, 'seed': SEED,
               'rank': rank, 'device': os.environ['CUDA_VISIBLE_DEVICES'], 'host': socket.gethostname()})
    gate = attempt / 'inference-gate.json'
    while not gate.exists():
        if os.getppid() == 1:
            raise SystemExit('Shard driver exited before opening the parity gate')
        time.sleep(1)
    if read(gate)['status'] != 'PASS':
        raise ValueError('Shard parity gate failed')
    record_predictions(cases, model, processor, attempt / f'rank-{rank:02d}-progress.json')


def sum_progress(attempt, statuses):
    rows = [read(attempt / f'rank-{rank:02d}-progress.json') if (attempt / f'rank-{rank:02d}-progress.json').exists()
            else {} for rank in range(LANES)]
    return sum(row.get('done', 0) for row in rows), all(row.get('status') in statuses for row in rows)


def run_shard(number):
    sys.path.insert(0, str(POOL))
    from poollib.monitor import progress

    node = os.environ['COMPUTE_POOL_NODE']
    allowed = (TASK / 'configs/navtest-dlc-nodes.txt').read_text().splitlines()
    if node != socket.gethostname() or node.removesuffix('-master-0') not in allowed:
        raise ValueError(f'Node is outside the requested NAVTEST allocation: {node}')
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices) != LANES or len(set(devices)) != LANES:
        raise ValueError(f'Expected 16 distinct GPU devices, received {devices}')
    cases = load_manifest(number)
    root = shard_dir(number)
    attempt = root / 'attempts' / Path(os.environ['COMPUTE_POOL_RUN_DIR']).name
    attempt.mkdir(parents=True, exist_ok=False)
    with (root / 'lease.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spawn_devices(number, node, devices, cases, attempt, progress)


def spawn_devices(number, node, devices, cases, attempt, progress):
    children = []
    total = len(cases)
    progress(0, total, 'super-navtest-parity')
    try:
        for rank, device in enumerate(devices):
            cache = attempt / f'cache-{rank:02d}'
            (cache / 'torch/kernels').mkdir(parents=True)
            env = os.environ | {'CUDA_VISIBLE_DEVICES': device, 'XDG_CACHE_HOME': str(cache)}
            arguments = [sys.executable, '-u', __file__, 'device', str(number), '--rank', str(rank), '--attempt', str(attempt)]
            with (attempt / f'rank-{rank:02d}.log').open('wb') as stream:
                children.append(subprocess.Popen(arguments, env=env, stdout=stream, stderr=subprocess.STDOUT))
        opened = False
        while True:
            codes = [child.poll() for child in children]
            failed = {rank: code for rank, code in enumerate(codes) if code not in (0, None)}
            if failed:
                raise RuntimeError(f'Shard {number} rank failures: {failed}; see {attempt}')
            if not opened:
                parity = list(attempt.glob('rank-*-parity.json'))
                if len(parity) == LANES:
                    rows = [read(path) for path in parity]
                    if (any((row['status'], row['seed'], row['host']) != ('PASS', SEED, node) for row in rows)
                            or {row['device'] for row in rows} != set(devices)):
                        raise ValueError(f'Invalid node parity receipts in {attempt}')
                    write_json(attempt / 'inference-gate.json', {'status': 'PASS', 'ranks': LANES, 'time': utc()})
                    print(f'{node}: all 16 ranks replayed DSW trajectories exactly', flush=True)
                    opened = True
            done, complete = sum_progress(attempt, {'PASS'})
            progress(done, total, 'super-navtest-inference' if opened else 'super-navtest-parity')
            if all(code == 0 for code in codes):
                if not complete or not opened or done != total:
                    raise ValueError(f'Shard {number} finished without complete receipts')
                break
            time.sleep(5)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    for case in cases:
        token = case['token']
        check_prediction(read(PRED / f'{token}.json'), token)
    receipt = {'status': 'PASS', 'node': node, 'time': utc(), 'seed': SEED, 'shard': number,
               'devices': LANES, 'scenes': total, 'attempt': str(attempt)}
    write_json(shard_dir(number) / 'finished.json', receipt)
    print(receipt, flush=True)


def accept_predictions():
    checkpoint = read(HANDOVER / 'checkpoint.json')
    partitions = set()
    receipts = []
    for part in checkpoint['shards']:
        number = part['number']
        shard = {row['token'] for row in load_manifest(number)}
        receipt = read(shard_dir(number) / 'finished.json')
        if (receipt['status'], receipt['seed'], receipt['shard'], receipt['scenes']) != ('PASS', SEED, number, len(shard)):
            raise ValueError(f'Shard {number} has an invalid acceptance receipt')
        pool_id = Path(receipt['attempt']).name
        result = read(POOL / 'pools/main/results' / f'{pool_id}.json')
        if result['status'] != 'COMPLETE':
            raise ValueError(f'Public pool task {pool_id} is incomplete')
        if partitions & shard:
            raise ValueError('Cloud shards overlap')
        partitions |= shard
        receipts.append(receipt)
    expected = {row['token'] for row in read(MANIFEST)}
    local = set(read(HANDOVER / 'dsw-committed-tokens.json'))
    published = {path.stem for path in PRED.glob('*.json')}
    if local & partitions or local | partitions != expected or published != expected or len(expected) != TOTAL:
        raise ValueError('DSW and DLC prediction partitions do not match full NAVTEST')
    for token in expected:
        check_prediction(read(PRED / f'{token}.json'), token)
    result = {'status': 'PASS', 'utc': utc(), 'seed': SEED, 'total': TOTAL, 'model': MODEL,
              'predicted': TOTAL, 'failed': 0, 'dsw_scenes': len(local), 'dlc_scenes': len(partitions), 'dlc': receipts}
    write_json(RUN / 'prediction-accepted.json', result)
    write_json(RUN / 'prediction-progress.json', result)
    print(result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('shard', 'device', 'accept'))
    p.add_argument('number', type=int, nargs='?', choices=range(1, 4))
    p.add_argument('--rank', type=int, choices=range(LANES))
    p.add_argument('--attempt', type=Path)
    args = p.parse_args()
    if args.action == 'accept':
        accept_predictions()
    elif args.action == 'shard' and args.number is not None:
        run_shard(args.number)
    elif None not in (args.number, args.rank, args.attempt):
        run_device(args.number, args.rank, args.attempt)
    else:
        p.error('shard number and device rank are required')


if __name__ == '__main__':
    main()
