"""Run matched single-trajectory TUNE and NAVTEST checkpoint evaluations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
import time

import full_navtest
from full_navtest import RUN, SEED, check_prediction, read, utc
from prepare import TASK, write_json
from sft_data import SFT, digest
from sft_train import load_overlay, publish

CARDS = 16


def cases(split):
    path = SFT / f'{split}.json'
    receipt = read(SFT / 'input-accepted.json')
    if receipt['hashes'][split] != digest(path):
        raise ValueError(f'Frozen {split} manifest changed')
    rows = read(path)
    if len(rows) != receipt['scenes'][split]:
        raise ValueError(f'Unexpected {split} coverage')
    return rows


def audit_caches(split):
    from score_probe import SCORER

    sys.path.insert(0, str(SCORER))
    from contract import V2_RUN

    def ready(row):
        first = Path(row['metric_cache']).is_file()
        second = (V2_RUN / 'metric_cache_v2' / row['log_name'] / 'unknown' / row['token'] / 'metric_cache.pkl').is_file()
        return row['token'], first, second

    cohort = cases(split)
    with ThreadPoolExecutor(max_workers=24) as pool:
        missing = [row for row in pool.map(ready, cohort) if not all(row[1:])]
    result = {'status': 'PASS' if not missing else 'INCOMPLETE', 'split': split, 'time': utc(),
              'scenes': len(cohort), 'missing': missing}
    write_json(SFT / f'{split}-cache-accepted.json', result)
    if missing:
        raise ValueError(f'{len(missing)} {split} metric caches are missing')


def infer_rank(args, shard, directory):
    import torch
    from alpamayo2_super import helper
    from annotate import load_model
    from concurrency_probe import prefetch
    from plan_probe import predict_case

    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'PPU-ZW810E':
        raise ValueError('Matched inference needs one PPU-ZW810E per process')
    prediction_dir = args.output / 'predictions'
    rows = shard[args.rank::CARDS]
    pending = []
    for row in rows:
        path = prediction_dir / f"{row['token']}.json"
        if path.is_file():
            check_prediction(read(path), row['token'])
        else:
            pending.append(row)
    receipt = directory / f'rank-{args.rank:02d}.json'
    done = len(rows) - len(pending)
    if pending:
        time.sleep(0.4 * args.rank)
        model = load_model()
        processor = helper.get_processor(model.tokenizer, model.config)
        baseline = read(RUN / 'concurrency-check/prefetch.json')[args.rank]
        anchor = next(row for row in read(RUN / 'concurrency-check/cohort.json') if row['token'] == baseline['token'])
        replay = predict_case(model, processor, anchor, SEED)
        if (baseline['plans'], baseline['cot']) != (replay['plans'], replay['cot']):
            raise ValueError(f"Released Super control replay disagrees for {anchor['token']}")
        if args.vlm:
            load_overlay(model, args.vlm, 'vlm.')
        if args.expert:
            load_overlay(model, args.expert, 'expert.')
        write_json(directory / f'rank-{args.rank:02d}-control.json', {'status': 'PASS', 'token': anchor['token'],
                   'seed': SEED, 'time': utc(), 'vlm': str(args.vlm) if args.vlm else None,
                   'expert': str(args.expert) if args.expert else None})
        for row, future in prefetch(model, processor, pending):
            token = row['token']
            for attempt in range(3):
                try:
                    pred = predict_case(model, processor, row, SEED, prepared=future.result() if attempt == 0 else None)
                    check_prediction(pred, token)
                    break
                except (OSError, ValueError):
                    if attempt == 2:
                        raise
                    time.sleep(0.3 * (attempt + 1))
            write_json(prediction_dir / f'{token}.json', pred)
            done += 1
            if done == 1 or done % 4 == 0:
                write_json(receipt, {'status': 'RUNNING', 'done': done, 'total': len(rows), 'time': utc()})
    write_json(receipt, {'status': 'PASS', 'done': done, 'total': len(rows), 'time': utc()})


def wait_children(children, receipts, total, phase, finish=None):
    publish(0, total, phase)
    try:
        while True:
            codes = [child.poll() for child in children]
            bad = {index: status for index, status in enumerate(codes) if status not in (None, 0)}
            if bad:
                raise RuntimeError(f'Child processes failed: {bad}')
            completed = sum(receipts())
            publish(completed, total, phase)
            ready = finish(completed) if finish is not None else True
            if ready and all(status == 0 for status in codes):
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


def infer(args):
    rows = cases(args.split)[args.shard::args.shards]
    directory = args.output / f'shard-{args.shard:02d}'
    directory.mkdir(parents=True, exist_ok=True)
    if args.rank is not None:
        return infer_rank(args, rows, directory)
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices) != CARDS or len(set(devices)) != CARDS:
        raise ValueError('The checkpoint inference shard needs 16 allocated devices')
    (args.output / 'predictions').mkdir(exist_ok=True)
    ranks = [directory / f'rank-{rank:02d}.json' for rank in range(CARDS)]
    children = []
    started = time.monotonic()
    for rank, device in enumerate(devices):
        command = [sys.executable, '-B', '-u', __file__, *sys.argv[1:], '--rank', str(rank)]
        with (directory / f'rank-{rank:02d}.log').open('ab') as log:
            env = os.environ | {'CUDA_VISIBLE_DEVICES': device}
            children.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
    ready = directory / 'pipeline-ready.json'

    def shard_progress():
        counts = [read(path)['done'] for path in ranks if path.is_file()]
        if sum(counts) and not ready.exists():
            write_json(ready, {'status': 'PASS', 'seed': SEED, 'shard': args.shard, 'time': utc()})
        return counts

    wait_children(children, shard_progress, len(rows), 'inference')
    for row in rows:
        check_prediction(read(args.output / 'predictions' / f"{row['token']}.json"), row['token'])
    write_json(directory / 'accepted.json', {'status': 'PASS', 'seed': SEED, 'split': args.split, 'shard': args.shard,
               'scenes': len(rows), 'time': utc(), 'seconds': time.monotonic() - started,
               'vlm': str(args.vlm) if args.vlm else None, 'expert': str(args.expert) if args.expert else None})


def score(args):
    cohort = cases(args.split)
    if args.version:
        full_navtest.RUN = args.output
        full_navtest.MANIFEST = SFT / f'{args.split}.json'
        full_navtest.PRED = args.output / 'predictions'
        full_navtest.ERRORS = args.output / 'errors'
        full_navtest.TOTAL = len(cohort)
        return full_navtest.score(args.version, workers=4 if args.version == 1 else 8,
                                  split='TUNE' if args.split == 'tune' else 'NAVTEST')
    pipeline = None
    if args.pipeline:
        pipeline = {'scorer_started': utc(), 'scored_before_inference_complete': 0}
        execution = read(args.output / 'execution.json')
        jobs = execution['predict_jobs']
        if (execution['seed'], execution['split'], len(jobs)) != (SEED, args.split, args.shards):
            raise ValueError('Evaluation pipeline has unexpected inference jobs')
        pool_dir = Path(os.environ['COMPUTE_POOL_DIRECTORY'])

        def check_inference(completed):
            passed = 0
            for job in jobs:
                receipt = pool_dir / 'results' / f'{job}.json'
                invalid = pool_dir / 'invalid' / receipt.name
                if invalid.is_file():
                    raise ValueError(f'Inference task {job} is invalid')
                if receipt.is_file():
                    result = read(receipt)
                    if result['status'] != 'COMPLETE':
                        raise ValueError(f'Inference task {job} ended with {result["status"]}')
                    passed += 1
            if passed != len(jobs):
                pipeline['scored_before_inference_complete'] = completed
                return False
            pipeline.setdefault('inference_complete_observed', utc())
            return True

    children = []
    for version in (1, 2):
        command = [sys.executable, '-B', '-u', __file__, *sys.argv[1:], '--version', str(version)]
        with (args.output / f'v{version}-score.log').open('ab') as log:
            children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
    progress = [args.output / f'v{v}-progress.json' for v in (1, 2)]
    wait_children(children, lambda: [read(path)['scored'] for path in progress if path.is_file()],
                  len(cohort) * 2, 'scoring', finish=check_inference if pipeline is not None else None)
    expected = {row['token'] for row in cohort}
    if {path.stem for path in (args.output / 'predictions').glob('*.json')} != expected:
        raise ValueError('Scored evaluation prediction coverage changed')
    parts = [read(args.output / f'shard-{i:02d}/accepted.json') for i in range(args.shards)]
    if [(r['shard'], r['scenes'], r['seed']) for r in parts] != [(i, len(cohort[i::args.shards]), SEED) for i in range(args.shards)]:
        raise ValueError('Inference shard coverage receipts differ from the evaluation manifest')
    metrics = [read(args.output / f'v{version}-accepted.json') for version in (1, 2)]
    if any(r['status'] != 'PASS' or r['seed'] != SEED or r['scored'] != len(cohort) for r in metrics):
        raise ValueError('Both scorers must pass on the full cohort')
    result = {'status': 'PASS', 'seed': SEED, 'scenes': len(cohort), 'split': args.split, 'time': utc(),
              'PDMS': metrics[0]['value'], 'ePDMS': metrics[1]['value'], 'sources': parts}
    if pipeline is not None:
        result['pipeline'] = pipeline
    write_json(args.output / 'accepted.json', result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'infer', 'score'))
    parser.add_argument('split', choices=('tune', 'test'))
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=3)
    parser.add_argument('--rank', type=int)
    parser.add_argument('--version', type=int, choices=(1, 2))
    parser.add_argument('--pipeline', action='store_true')
    parser.add_argument('--vlm', type=Path)
    parser.add_argument('--expert', type=Path)
    args = parser.parse_args()
    if args.action == 'audit':
        return audit_caches(args.split)
    if args.output is None or not 0 <= args.shard < args.shards:
        parser.error('An output directory and valid shard number are required')
    return {'infer': infer, 'score': score}[args.action](args)


if __name__ == '__main__':
    main()
