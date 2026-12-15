"""Dispatch real Edge feature workers on allocated PPU slots, with a numeric lane gate."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import os
from pathlib import Path
import socket
import subprocess
from time import monotonic, sleep
from types import SimpleNamespace

from extract import HERE, SPECS, check_root, chunk_rows, digest, plan_binding, read, save, verify, verify_chunk


SFT_PYTHON = '/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python'
RELEASE_PYTHON = '/mnt/workspace/Alpamayo/public/envs/alpamayo-drivers-ppu22/bin/python'


def plans(args):
    return {s: args.plans / s / 'plan.json' for s in args.splits}


def run_workers(args, root, lanes, bind, *, expected_priority):
    root.mkdir(parents=True, exist_ok=True)
    effective_cpus = sorted(os.sched_getaffinity(0))
    visible = os.getenv('CUDA_VISIBLE_DEVICES', '')
    devices = visible.split(',') if visible else [str(i) for i in range(args.devices)]
    if len(devices) != args.devices or len(set(devices)) != args.devices:
        raise ValueError(f'Expected {args.devices} allocated devices, received {devices}')
    count = len(devices) * lanes
    if len(effective_cpus) < count:
        raise ValueError(f'Expected at least {count} visible host CPUs, observed {len(effective_cpus)}')
    timing = monotonic()
    log = root / 'logs'
    log.mkdir(exist_ok=True)
    workers = {}
    alerted = False
    with ExitStack() as stack:
        try:
            for rank in range(count):
                device = devices[rank % len(devices)]
                cpu_list = ','.join(map(str, effective_cpus[rank::count]))
                command = ['taskset', '-c', cpu_list, 'bash', str(HERE / 'run.sh'), 'run', str(args.plans), str(root),
                           '--rank', str(rank), '--ranks', str(count), '--splits', *args.splits]
                destination = stack.enter_context((log / f'rank{rank:03}.log').open('a'))
                print(f'Rank {rank}, PPU {device}, CPUs {cpu_list}', file=destination, flush=True)
                workers[rank] = subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=device,
                                                EDGE_PYTHON=bind), stdout=destination, stderr=subprocess.STDOUT)
            while workers:
                for rank, proc in list(workers.items()):
                    code = proc.poll()
                    if code is not None:
                        if code:
                            raise RuntimeError(f'Edge lane {rank} exited {code}; see {log / f"rank{rank:03}.log"}')
                        workers.pop(rank)
                if expected_priority and not alerted and priority_ready(args, root):
                    alerted = True
                if workers:
                    sleep(2)
        finally:
            for proc in workers.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in workers.values():
                proc.wait()
    elapsed = monotonic() - timing
    verify(SimpleNamespace(splits=args.splits, plans=args.plans, output=root, devices=args.devices))
    return timings(args, root, lanes, elapsed, len(effective_cpus))


def priority_ready(args, root):
    marker = root / 'priority-ready.json'
    if marker.exists():
        return True
    selected = {}
    for split, path in plans(args).items():
        info = read(path)
        chunks = [c for c in info['chunks'] if c.get('priority')]
        if chunks:
            selected[split] = (path, chunks)
    if not selected or not all((root / split / c['name'] / 'complete.json').is_file()
                               for split, (_, chunks) in selected.items() for c in chunks):
        return False
    summaries = {}
    for split, (path, chunks) in selected.items():
        sha = digest(path)
        for c in chunks:
            rows = chunk_rows(path, c)
            verify_chunk(root / split / c['name'], rows, c['sha256'], sha)
        summaries[split] = dict(count=sum(c['count'] for c in chunks), plan_sha256=sha,
                                chunks=[c['name'] for c in chunks])
    save(marker, dict(status='accepted', splits=summaries))
    print(f'Priority cases ready: {summaries.keys()}', flush=True)
    return True


def timings(args, root, lanes, elapsed, cores):
    commits = [read(root / split / c['name'] / 'complete.json') for split, path in plans(args).items()
               for c in read(path)['chunks']]
    scenes = sum(c['count'] for c in commits)
    active = max(c['finished_unix_s'] for c in commits) - min(c['started_unix_s'] for c in commits)
    cpu = sum(c['cpu_s'] for c in commits)
    return dict(lanes=lanes, physical_ppus=args.devices, cpu_affinity_cores=cores, scenes=scenes,
                orchestration_seconds=elapsed, concurrent_processing_seconds=active,
                cpu_core_seconds=cpu, cpu_mean_active_cores=cpu / active,
                scenes_per_second=scenes / active, scenes_per_second_per_ppu=scenes / active / args.devices,
                max_worker_allocated_mib=max(c['max_allocated_mib'] for c in commits),
                max_worker_reserved_mib=max(c['max_reserved_mib'] for c in commits),
                input_wait_worker_seconds=sum(c['input_wait_s'] for c in commits),
                vla_forward_worker_seconds=sum(c['forward_s'] for c in commits))


def gate(args, variant, python):
    reference = args.output / 'lanes-1'
    benchmarks = []
    for lanes in args.lanes:
        root = args.output / f'lanes-{lanes}'
        result = run_workers(args, root, lanes, python, expected_priority=False)
        arrays = 0
        for split, path in plans(args).items():
            for c in read(path)['chunks']:
                name = c['name']
                expected = read(reference / split / name / 'complete.json')['files']
                actual = read(root / split / name / 'complete.json')['files']
                if actual != expected:
                    mismatch = [field for field in SPECS if expected[field] != actual[field]]
                    raise ValueError(f'Lane {lanes} differs bitwise on {split}/{name}: {mismatch}')
                arrays += len(expected)
        result['bitwise_array_matches'] = arrays
        benchmarks.append(result)
        print(f'{variant}, lanes {lanes}: {result}', flush=True)
    best = max(benchmarks, key=lambda item: item['scenes_per_second'])
    result = dict(status='accepted', variant=variant, node=socket.gethostname(), selected_lanes=best['lanes'],
                  benchmarks=benchmarks, plan_hashes={s: digest(p) for s, p in plans(args).items()},
                  completed_at=datetime.now(timezone.utc).isoformat())
    save(args.output / 'gate.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['gate', 'formal'])
    parser.add_argument('plans', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--devices', type=int, default=16)
    parser.add_argument('--splits', choices=['TRAIN', 'TUNE', 'TEST'], nargs='+', default=['TRAIN', 'TUNE', 'TEST'])
    parser.add_argument('--lanes', type=int, choices=[1, 2, 4], nargs='+')
    parser.add_argument('--gate', type=Path)
    args = parser.parse_args()
    check_root(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    variant, = {plan_binding(p)['checkpoint']['variant'] for p in plans(args).values()}
    python = SFT_PYTHON if variant == 'sft-g2-e004' else RELEASE_PYTHON
    if args.mode == 'gate':
        args.lanes = args.lanes or [1, 2, 4]
        if args.lanes[0] != 1 or len(set(args.lanes)) != len(args.lanes):
            parser.error('Gate requires a one-lane baseline followed by distinct lane counts')
        gate(args, variant, python)
        return
    if args.gate is None or args.lanes:
        parser.error('Formal launch requires --gate and uses the gate-selected lane count')
    accepted = read(args.gate)
    if accepted['status'] != 'accepted' or accepted['variant'] != variant or accepted['node'] != socket.gethostname():
        raise ValueError('Gate does not belong to this model and physical node')
    processed = run_workers(args, args.output, accepted['selected_lanes'], python, expected_priority=True)
    save(args.output / 'formal-timings.json', dict(variant=variant, **processed))


if __name__ == '__main__':
    main()
