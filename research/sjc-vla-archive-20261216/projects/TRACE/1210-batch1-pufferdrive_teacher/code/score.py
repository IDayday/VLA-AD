"""Audit coverage and aggregate the official team Evaluator metrics."""

import argparse
import asyncio
import json
import sys
from collections import Counter
from contextlib import aclosing
from pathlib import Path

from run_eval import BASELINE, MANIFEST, SEEDS, TEMPLATE, config, digest, write_json

sys.path.insert(0, str(BASELINE))
from aggregate_campaign import aggregate, read_receipts


async def log_identity(row, warmup_us, requested_steps):
    from alpasim_utils.logs import async_read_pb_log

    root = Path(row['rollout_directory'])
    metadata = None
    identity_confirmed = False
    async with aclosing(async_read_pb_log(str(root / 'rollout.asl'), raise_on_malformed=True)) as stream:
        async for entry in stream:
            kind = entry.WhichOneof('log_entry')
            if kind == 'rollout_metadata':
                metadata = entry.rollout_metadata
            elif kind == 'driver_session_request':
                request = entry.driver_session_request
                if (request.random_seed, request.session_uuid) != (row['seed'], row['rollout_uuid']):
                    raise ValueError(f'Driver session identity mismatch: {root}')
                identity_confirmed = True
            elif kind == 'driver_request' and metadata is not None and identity_confirmed:
                session = metadata.session_metadata
                first_call_us = entry.driver_request.time_now_us - session.render_start_timestamp_us
                if metadata.force_gt_duration != warmup_us or first_call_us != warmup_us:
                    raise ValueError(f'Unexpected warmup or first teacher call: {root}')
                if not 0 < session.n_sim_steps <= requested_steps:
                    raise ValueError(f'Unexpected simulation horizon: {root}')
                return session.n_sim_steps
    raise ValueError(f'Missing driver session identity or first call: {root}')


async def audit(rows, warmup_us, requested_steps):
    steps = Counter()
    # Keep the early-frame ASL audit bounded on CPFS.
    for start in range(0, len(rows), 16):
        steps.update(await asyncio.gather(*(log_identity(row, warmup_us, requested_steps)
                                            for row in rows[start:start + 16])))
    return dict(sorted(steps.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('batches', type=Path, nargs='+')
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    results = read_receipts(args.batches)
    expected = set()
    protocols = set()
    for batch in args.batches:
        plan = json.loads((batch / 'batch.json').read_text())
        if plan['manifest_sha256'] != digest(MANIFEST):
            raise ValueError(f'Inconsistent team manifest: {batch}')
        protocols.add((plan['policy_variant'], plan.get('warmup_us', 2_200_000), plan['smoke_steps']))
        for case in plan['cases']:
            expected.add(('pufferdrive', case['seed'], case['clip_id']))
    if args.full:
        from campaign import manifest

        full = {('pufferdrive', seed, clip) for clip in manifest('eval875') for seed in SEEDS}
        if expected != full or len(full) != 2625:
            raise RuntimeError('Formal acceptance requires the complete 875 × 3 panel')
    if set(results) != expected:
        missing = sorted(expected - set(results))
        raise RuntimeError(f'Missing {len(missing)} rollout keys out of {len(expected)}: {missing[:12]}')
    rows = [results[key] for key in sorted(expected)]
    versions = {tuple(row[key] for key in ('runtime', 'renderer', 'driver', 'physics')) for row in rows}
    if len(protocols) != 1 or len(versions) != 1:
        raise ValueError(f'Inconsistent runtime or policy configuration: {versions}')
    variant, warmup_us, requested_steps = next(iter(protocols))
    if {row['policy_variant'] for row in rows} != {variant}:
        raise ValueError(f'Rollout variant does not match the plan: {variant}')
    steps = asyncio.run(audit(rows, warmup_us, requested_steps))
    args.output.mkdir(parents=True)
    cfg = TEMPLATE / 'eval-config.yaml'
    metrics = aggregate(rows, args.output / 'official', cfg)
    if args.full:
        per_seed = {seed: aggregate([row for row in rows if row['seed'] == seed],
                                     args.output / str(seed), cfg) for seed in SEEDS}
    else:
        per_seed = {}
    summary = json.loads((args.output / 'official/results-summary.json').read_text())
    failures = Counter(row['failure_reason'] for row in summary['rollouts'] if not row['passed'])
    write_json(args.output / 'ACCEPTANCE.json', {
        'status': 'SCORED', 'scope': 'eval875' if args.full else 'smoke', 'coverage': len(results),
        'planned_rollouts': len(expected), 'verified_driver_seeds': len(rows),
        'protocol': {'policy_variant': variant, 'warmup_us': warmup_us,
                     'requested_steps': requested_steps, 'observed_steps': steps},
        'versions': dict(zip(('runtime', 'renderer', 'driver', 'physics'), next(iter(versions)))),
        'corridor_threshold_m': config(cfg)['aggregation_modifiers']['max_dist_to_gt_trajectory'],
        'metrics': metrics, 'by_seed': per_seed, 'failure_counts': dict(failures),
    })
    print(json.dumps({'metrics': metrics, 'failures': failures}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
