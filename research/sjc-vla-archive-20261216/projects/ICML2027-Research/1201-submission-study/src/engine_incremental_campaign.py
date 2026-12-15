"""Run a density-balanced, physically exact incremental strategy campaign."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from time import perf_counter

from engine_acquire import Board, run_strategy
from engine_incremental import fingerprints, verify
from engine_incremental_hybrid import run_hybrid
from engine_nuplan import WORLDS, write_atomic
from engine_policy_campaign import ACTIONS


CONTRASTS = ('prefix_incremental', 'across', 'prefix_within', 'prefix_hybrid')


def benchmark(job):
    record, index, seconds, actions, worlds = job
    board = Board(record, seconds, actions, worlds, allow_missing=True)
    regime_index = (index % 4)
    methods = list(CONTRASTS[regime_index:] + CONTRASTS[:regime_index])
    methods = (['stock', *methods] if index % 2 == 0 else [*methods, 'stock'])
    runs, state_receipts = {}, {}
    for method in methods:
        if method in ('stock', 'across'):
            outcome, frames = run_strategy(board, method)
        else:
            outcome, frames = run_hybrid(board, use_guard=method != 'prefix_incremental', exact_prefix=True,
                                         allow_cross_action=method == 'prefix_hybrid', track_reads=True)
        runs[method] = outcome
        state_receipts[method] = fingerprints(frames)
    started = perf_counter()
    verify(runs, state_receipts['stock'], state_receipts, board.leader)
    verification_s = perf_counter() - started
    native_calls = Counter()
    for method, result in runs.items():
        native_calls[method] = result['counts'].get('queried', 0)
        result['records'] = [dict(action=key[0], world=key[1], **row) for key, row in result['records'].items()]
    return dict(scenario=record, actions=list(board.plans), proposal_errors=board.candidate_errors,
                worlds=worlds, method_order=methods, methods=runs,
                exact_full_pose_and_velocity_parity=True, init_s=board.init_s, tracking_s=board.tracking_s,
                route_s=board.route_s, verification_s=verification_s,
                cross_action_queries_avoided=native_calls['prefix_within'] - native_calls['prefix_hybrid'])


def safe(job):
    try:
        return benchmark(job)
    except Exception:
        import traceback
        return dict(scenario=job[0], error=traceback.format_exc())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--only-token')
    parser.add_argument('--seconds', type=float, default=6.)
    parser.add_argument('--actions', nargs='+', default=ACTIONS)
    parser.add_argument('--worlds', nargs='+', choices=[r[0] for r in WORLDS], default=[r[0] for r in WORLDS])
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.workers < 1:
        parser.error('Shard index and worker count must be valid')
    manifest = args.manifest.read_bytes()
    frozen = json.loads(manifest)
    if not args.only_token and frozen.get('strata') != {'low': 4, 'middle': 4, 'high': 4}:
        parser.error('The formal command requires the 12-recording density manifest')
    parent = Path(__file__).resolve().parent
    sources = ('engine_incremental_campaign.py', 'engine_incremental.py', 'engine_incremental_hybrid.py',
               'engine_acquire.py', 'engine_nuplan.py', 'acquisition_trace.py')
    identity = dict(manifest_sha256=hashlib.sha256(manifest).hexdigest(), seconds=args.seconds,
                    source_sha256={f: hashlib.sha256((parent / f).read_bytes()).hexdigest() for f in sources},
                    actions=args.actions, worlds=args.worlds, contrasts=CONTRASTS)
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for index, record in enumerate(frozen['scenarios']):
        if index % args.shards != args.shard or (args.only_token and record['token'] != args.only_token):
            continue
        receipt = args.output / f'{record["token"]}.json'
        if receipt.is_file():
            previous = json.loads(receipt.read_bytes())
            if 'error' in previous or previous['run'] != json.loads(json.dumps(identity)):
                parser.error(f'Prior attempt differs or contains an error, see {receipt}')
            continue
        jobs.append((record, index, args.seconds, args.actions, args.worlds))

    failures = 0

    def publish(result):
        nonlocal failures
        token = result['scenario']['token']
        if 'error' in result:
            failures += 1
            print(token, result['error'], flush=True)
        else:
            per_step = {}
            for method, outcome in result['methods'].items():
                rows = []
                for row in outcome['records']:
                    steps = row.pop('steps', None)
                    if steps is not None:
                        rows.append(dict(action=row['action'], world=row['world'],
                                         compared_previous_source=row['compared_previous_source'], steps=steps))
                if rows:
                    per_step[method] = rows
            name = f'{token}.steps.json.gz'
            write_atomic(args.output / name, per_step, compressed=True)
            result['per_step_counters'] = name
            print(token, result['scenario'].get('density_stratum', 'development'),
                  {method: round(row['wall_s'], 3) for method, row in result['methods'].items()}, flush=True)
        result['run'] = identity
        write_atomic(args.output / f'{token}.json', result)

    if args.workers == 1:
        for job in jobs:
            publish(safe(job))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for future in as_completed(executor.submit(safe, job) for job in jobs):
                publish(future.result())
    if failures:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
