"""Compare actual same-action and cross-action acquisition on frozen nuPlan inputs."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from time import perf_counter

from engine_acquire import Board, actor_geometry, check_parity, run_strategy, signatures
from engine_nuplan import WORLDS, write_atomic


ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ['keep', 'accelerate', 'brake', 'left_nudge', 'nuplan_simple', 'nuplan_log_future', 'nuplan_idm_initial']
METHODS = ['stock', 'memo', 'within', 'across']


def hindsight(board, runs, fingerprints):
    """An oracle reads target outcomes only after all timed methods completed."""
    memo = runs['memo']['records']
    truth = fingerprints['stock']
    sticky = [key for key, row in memo.items() if row['source'] != 'geometry']
    traces = {}
    for key in sticky:
        values = tuple(tuple((token, box) for token, box in sorted(frame.items()) if token != board.leader)
                       for frame in truth[key])
        traces[key] = hashlib.sha256(repr(values).encode()).hexdigest()
    exact, _ = signatures(board)
    exact_keys = {exact[key][-1] for key in sticky}
    within = {(action, traces[(action, world)]) for action, world in sticky}
    across = set(traces.values())
    cross_possible = [[action, world] for action, world in sticky
                      if any(action != other_action and traces[(action, world)] == other_trace
                             for (other_action, _), other_trace in traces.items())]
    hard_positives = Counter()
    for method in METHODS:
        for row in runs[method]['records'].values():
            hard_positives[method] += int(row['source'] != 'queried' and row['bit'] == 1)
    return dict(total_cells=len(memo), geometry_cells=len(memo) - len(sticky), uncertain_cells=len(sticky),
                unique_ordinary_exact_input_cells=len(exact_keys), repeated_ordinary_input_cells=len(sticky) - len(exact_keys),
                oracle_min_within_action_sources=len(within), oracle_min_across_action_sources=len(across),
                oracle_extra_sources_possible_to_save=len(within) - len(across),
                oracle_cells_with_cross_action_trace_equivalence=cross_possible,
                positive_labels_without_rollout=dict(hard_positives))


def run(job):
    record, index, seconds, actions, submitted, world_names = job
    board = Board(record, seconds, actions, world_names, submitted, allow_missing=True)
    order = METHODS if index % 2 == 0 else METHODS[::-1]
    runs, fingerprints = {}, {}
    for method in order:
        results, traces = run_strategy(board, method)
        fingerprints[method] = {key: [actor_geometry(frame) for frame in trajectory] for key, trajectory in traces.items()}
        runs[method] = results
    stage = perf_counter()
    check_parity(board, runs, fingerprints)
    oracle = hindsight(board, runs, fingerprints)
    verification_s = perf_counter() - stage
    for data in runs.values():
        data['records'] = [dict(action=key[0], world=key[1], **row) for key, row in data['records'].items()]
    return dict(scenario=record, methods=runs, order=order, oracle=oracle, actions=list(board.plans),
                proposal_errors=board.candidate_errors, init_s=board.init_s, tracking_s=board.tracking_s,
                route_s=board.route_s, lead_scripts_s_included_in_init=board.lead_scripts_s,
                verification_s_not_in_method_times=verification_s, full_geometry_parity=True)


def safely(job):
    try:
        return run(job)
    except Exception:
        import traceback
        return dict(scenario=job[0], error=traceback.format_exc())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=6.)
    parser.add_argument('--actions', nargs='+', default=ACTIONS)
    parser.add_argument('--submitted', type=Path)
    parser.add_argument('--worlds', nargs='+', choices=[r[0] for r in WORLDS], default=[r[0] for r in WORLDS])
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--only-token')
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.shard < args.shards:
        parser.error('Workers must be positive and shard in [0, shards)')
    manifest_bytes = args.manifest.read_bytes()
    records = json.loads(manifest_bytes)['scenarios']
    if args.submitted:
        candidate_bytes = args.submitted.read_bytes()
        candidate_inputs = {row['token']: row['actions'] for row in map(json.loads, candidate_bytes.splitlines())}
    else:
        candidate_bytes = None
        candidate_inputs = {}
    identity = dict(manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                    candidate_sha256=hashlib.sha256(candidate_bytes).hexdigest() if candidate_bytes else None,
                    code_sha256={name: hashlib.sha256((ROOT / 'src' / name).read_bytes()).hexdigest()
                                 for name in ('engine_nuplan.py', 'engine_acquire.py', 'acquisition_trace.py',
                                              'engine_policy_campaign.py')},
                    seconds=args.seconds, actions=args.actions, worlds=args.worlds, methods=METHODS)
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = []
    for i, record in enumerate(records):
        if i % args.shards != args.shard or (args.only_token and record['token'] != args.only_token):
            continue
        if args.submitted and record['token'] not in candidate_inputs:
            continue
        receipt = args.output / f'{record["token"]}.json'
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if old['run'] != identity or 'error' in old:
                parser.error(f'Prior receipt differs or contains an error, see {receipt}')
            continue
        tasks.append((record, i, args.seconds, args.actions, candidate_inputs.get(record['token']), args.worlds))
    failures = 0

    def publish(result):
        nonlocal failures
        token = result['scenario']['token']
        result['run'] = identity
        write_atomic(args.output / f'{token}.json', result)
        failures += int('error' in result)
        print(token, result.get('error') or result['oracle'], flush=True)

    if args.workers == 1:
        for task in tasks:
            publish(safely(task))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for future in as_completed(executor.submit(safely, task) for task in tasks):
                publish(future.result())
    if failures:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
