"""Stop a verified CPU QA task so it can resume with a larger allocation."""
import argparse
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, '/mnt/workspace/compute-pool')
from poollib.common import atomic, process_identity, read, stamp
from pause_resume_node import marker, pgrp, running


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task')
    parser.add_argument('job')
    parser.add_argument('receipt', type=Path)
    parser.add_argument('--require-ready-task')
    parser.add_argument('--phase')
    args = parser.parse_args()
    pool = Path('/mnt/workspace/compute-pool/pools/main')
    claim = pool / 'claims' / args.task
    started = read(claim / 'STARTED.json')
    owner = read(claim / 'OWNER.json')
    spec = read(pool / 'tasks' / (args.task + '.json'))
    if (owner['instance_id'] != args.job or owner['allocation']['devices']
            or spec['resources']['gpus'] != 0
            or not set(spec['argv']) & {'phase3/shard_qa_resume', 'phase3/shard_qa_scaled'}
            or not args.task.startswith('wm2-p3-')):
        raise ValueError('Expected the assigned project CPU QA task')
    here = process_identity(os.getpid())
    if any(here[k] != started['node_identity'][k] for k in ('boot', 'pid_namespace')):
        raise ValueError('Different node or PID namespace')
    group = started['pgid']
    leader = started['identity']
    if process_identity(leader['pid']) != leader or pgrp(leader['pid']) != group:
        raise ValueError('Task leader changed')

    def members():
        found = []
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():
                continue
            pid = int(proc.name)
            try:
                if running(pid) and pgrp(pid) == group:
                    found.append(pid)
            except OSError:
                continue
        return found

    if args.phase is not None and read(claim / 'PROGRESS.json')['phase'] != args.phase:
        raise ValueError('The QA task has already changed stages')
    if args.require_ready_task:
        from poollib.common import Pool
        from poollib.queue import allocation, candidates, unmet
        from poollib.worker import authorized

        instance = Pool(pool)
        node_path = pool / 'nodes' / owner['node']
        current = read(node_path / 'LIVE.json')
        hello = read(node_path / 'HELLO.json')
        node = authorized(instance, hello)
        replacement = read(pool / 'tasks' / (args.require_ready_task + '.json'))
        conditions = replacement['requires_status']
        gate = [r for r in conditions if Path(instance.resolve(r['path'])) == args.receipt
                and r['status'] == 'QA_GROUP_EMPTY']
        if len(gate) != 1 or not node or read(pool / 'CONTROL.json')['status'] != 'RUNNING':
            raise ValueError('Replacement gate or node admission differs')
        local = node_path / 'CONTROL.json'
        if local.exists() and read(local).get('drain'):
            raise ValueError('Node is draining')
        replacement['requires_status'] = [r for r in conditions if r not in gate]
        others = [job['allocation'] for job in current['tasks'] if job['id'] != args.task]
        ready = candidates(instance, node)
        if unmet(instance, replacement, node) or allocation(replacement, node, others, ready) is None:
            raise ValueError('The replacement cannot claim this node at its current priority')
        print('REPLACEMENT_FITS', args.require_ready_task, flush=True)

    initial = members()
    for pid in initial:
        try:
            if running(pid) and marker(pid) != args.task and running(pid):
                raise ValueError('Unexpected task marker in QA process group')
        except (FileNotFoundError, ProcessLookupError):
            continue
    if process_identity(leader['pid']) != leader or marker(leader['pid']) != args.task:
        raise ValueError('Task leader or marker changed')
    os.killpg(group, signal.SIGTERM)
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline and members():
        time.sleep(.2)
    if members():
        raise RuntimeError('CPU QA process group is still active')
    atomic(args.receipt, dict(status='QA_GROUP_EMPTY', task=args.task, node=owner['node'],
                              pgid=group, time=stamp(), verified_processes=len(initial)))
    print('QA_GROUP_EMPTY', args.task, flush=True)


if __name__ == '__main__':
    main()
