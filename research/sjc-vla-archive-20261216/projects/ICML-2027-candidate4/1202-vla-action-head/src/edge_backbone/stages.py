"""Run bounded, normal-exit stages against the same G2 feature plan and output."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import os
import socket
import subprocess
from time import monotonic, sleep
from types import SimpleNamespace

from extract import HERE, TASK, digest, read, save, verify
from g2_handoff import G2_OUTPUT, G2_OUTPUT_ARG, G2_PLAN_ARG, G2_PLANS, G2_PYTHON, NODE, committed


STATES = TASK / 'runtime/edge_backbone/g2-stages'
WINDOW = TASK / 'runtime/edge-world-teacher/exports/world-gpu-window'
SPLITS = ['TRAIN', 'TEST', 'TUNE']
DEVICES = 16
LANES = 2
RANKS = DEVICES * LANES
QUOTA = 12


def jobs():
    data = {s: read(G2_PLANS / s / 'plan.json') for s in SPLITS}
    return [(key, c) for priority in (True, False) for key, plan in data.items()
            for c in plan['chunks'] if bool(c.get('priority')) == priority]


def rank_pending(existing):
    planned = jobs()
    return [sum(c['name'] not in existing[key]['receipts'] for key, c in planned[rank::RANKS])
            for rank in range(RANKS)]


def check_unchanged(before, after):
    for key, counts in before.items():
        if any(after[key]['receipts'].get(name) != expected for name, expected in counts['receipts'].items()):
            raise RuntimeError(f'Published scientific receipts changed in {key}')


def run(stage):
    ident = f'c4-1202-edge-g2-stage-{stage:02d}-v1'
    if socket.gethostname() != NODE or os.environ.get('COMPUTE_POOL_TASK') != ident:
        raise RuntimeError('The G2 stage must run under its exact project task on the original node')
    prior = read(WINDOW / 'partial-completion.json') if stage == 1 else read(STATES / f'stage-{stage - 1:02d}.json')
    end = read(WINDOW / 'world-window-end.json')
    if end['status'] not in ('world-accepted', 'world-ended-without-acceptance'):
        raise RuntimeError('World4Scorer evaluation window is still open')
    if prior['status'] not in ('accepted-controlled-partial-completion', 'accepted-stage-completion'):
        raise RuntimeError('Previous G2 stage lacks scientific acceptance')
    before = committed(G2_OUTPUT)
    check_unchanged(prior['committed'], before)
    missing = rank_pending(before)
    if not any(missing):
        raise RuntimeError('The full feature collection was already complete before this stage')
    expected_chunks = sum(min(QUOTA, n) for n in missing)
    root = STATES / f'stage-{stage:02d}-logs'
    root.mkdir(parents=True, exist_ok=True)
    cpus = sorted(os.sched_getaffinity(0))
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices)) != DEVICES or len(cpus) < RANKS:
        raise RuntimeError('Expected 16 physical devices and 32 available host CPU slots')
    started = monotonic()
    processes = {}
    with ExitStack() as files:
        try:
            for rank, count in enumerate(missing):
                if not count:
                    continue
                log = files.enter_context((root / f'rank{rank:02d}.log').open('a'))
                cpumask = ','.join(map(str, cpus[rank::RANKS]))
                argv = ['taskset', '-c', cpumask, 'bash', str(HERE / 'run.sh'), 'run', G2_PLAN_ARG, G2_OUTPUT_ARG,
                        '--rank', str(rank), '--ranks', str(RANKS), '--max-chunks', str(QUOTA), '--splits', *SPLITS]
                env = dict(os.environ, EDGE_PYTHON=str(G2_PYTHON), CUDA_VISIBLE_DEVICES=devices[rank % DEVICES])
                processes[rank] = subprocess.Popen(argv, cwd=TASK, env=env, stdout=log, stderr=subprocess.STDOUT)
            while processes:
                for rank, child in list(processes.items()):
                    code = child.poll()
                    if code is not None:
                        if code:
                            raise RuntimeError(f'G2 stage worker {rank} exited {code}; see {root}')
                        del processes[rank]
                if processes:
                    sleep(2)
        finally:
            for child in processes.values():
                if child.poll() is None:
                    child.terminate()
            for child in processes.values():
                child.wait()
    after = committed(G2_OUTPUT)
    check_unchanged(before, after)
    grown = {k: after[k]['scenes'] - before[k]['scenes'] for k in SPLITS}
    new_chunks = sum(after[k]['chunks'] - before[k]['chunks'] for k in SPLITS)
    if new_chunks != expected_chunks:
        raise RuntimeError(f'Expected {expected_chunks} new committed chunks, observed {new_chunks}')
    pending = rank_pending(after)
    complete = not any(pending)
    if complete:
        verify(SimpleNamespace(plans=G2_PLANS, output=G2_OUTPUT, devices=DEVICES, splits=SPLITS))
    receipt = dict(status='accepted-stage-completion', job=ident, stage=stage, elapsed_s=monotonic() - started,
                   node=NODE, new_chunks=new_chunks, new_scenes=grown, committed=after,
                   full_collection_accepted=complete, max_rank_chunks_remaining=max(pending),
                   plan_hashes={k: digest(G2_PLANS / k / 'plan.json') for k in SPLITS},
                   completed_at=datetime.now(timezone.utc).isoformat())
    save(STATES / f'stage-{stage:02d}.json', receipt)
    print({key: val for key, val in receipt.items() if key != 'committed'}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=int, nargs='?')
    args = parser.parse_args()
    if args.stage is None:
        before = read(WINDOW / 'partial-completion.json')['committed']
        missing = rank_pending(before)
        print(dict(required_stages=(max(missing) + QUOTA - 1) // QUOTA, per_rank_chunks=missing,
                   committed={k: (v['scenes'], v['chunks']) for k, v in before.items()}))
    else:
        run(args.stage)


if __name__ == '__main__':
    main()
