"""Run the unchanged third FIT teacher block on the other admitted DLC node."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep

import export as world
from export_canonical import canonical


COHORT = 'full-fit-part-3'
NODE = 'dlch36bkb1sl1c3u-master-0'


def publish(root, target, plan):
    for name in ('plan.json', 'rows.json'):
        if world.teacher.sha(root / name) != world.teacher.sha(target / name):
            raise ValueError(f'Relocated FIT binding differs from original {name}')
    completed = world.read(root / 'complete.json')
    if (completed['status'] != 'accepted' or completed['count'] != plan['count']
            or completed['node'] != NODE or completed['teacher_npz_sha256'] != world.teacher.sha(root / 'teacher.npz')):
        raise ValueError('Relocated FIT block is not ready for atomic publication')
    names = ('chunks', 'gate', 'logs', 'teacher.npz', 'complete.json')
    if any((target / name).exists() for name in names):
        raise RuntimeError('The original FIT target has been touched by another run')
    for name in names:
        (root / name).rename(target / name)
    world.write_json(root / 'publication.json', dict(node=NODE, target=str(target), count=plan['count'],
        unmodified_rows_sha256=world.teacher.sha(target / 'rows.json'),
        verified_file_sha256=world.teacher.sha(target / 'teacher.npz'),
        receipt_sha256=world.teacher.sha(target / 'complete.json')))


def main():
    if (socket.gethostname() != NODE or os.environ.get('COMPUTE_POOL_NODE') != NODE
            or not os.environ.get('COMPUTE_POOL_TASK')):
        raise RuntimeError('Expected the approved, JobId-bound release node')
    root, target = (world.ROOT / name for name in (COHORT + '-release-node', COHORT))
    started = monotonic()
    plan = world.bind_plan(root, COHORT)
    _, rows = world.validated_rows(root)
    cpus = sorted(os.sched_getaffinity(0))
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices)) != world.CUDA_COUNT or len(cpus) < world.CUDA_COUNT:
        raise RuntimeError('Expected 16 allocated PPUs and at least 16 host cores')
    for directory in ('chunks', 'gate', 'logs'):
        (root / directory).mkdir(exist_ok=True)
    processes = {}
    with ExitStack() as files:
        try:
            for rank, device in enumerate(devices):
                output = files.enter_context((root / 'logs' / f'rank{rank:02d}.log').open('a'))
                mask = ','.join(map(str, cpus[rank::world.CUDA_COUNT]))
                command = ['taskset', '-c', mask, sys.executable, '-Bu', world.__file__,
                           'worker', str(root), '--rank', str(rank)]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, HF_HUB_OFFLINE='1',
                           TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                processes[rank] = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=env)
            gate = root / 'gate' / 'accepted.json'
            receipts = [root / 'gate' / f'rank{rank:02d}.json' for rank in processes]
            while processes:
                for rank, process in list(processes.items()):
                    status = process.poll()
                    if status is not None:
                        if status:
                            raise RuntimeError(f'W4S relocated worker {rank} failed, see {root / "logs"}')
                        del processes[rank]
                if not gate.is_file() and all(receipt.is_file() for receipt in receipts):
                    world.verify_gate(root, plan)
                if processes:
                    sleep(0.5)
        finally:
            for process in processes.values():
                if process.poll() is None:
                    process.terminate()
            for process in processes.values():
                process.wait()
    world.merge(root, plan, rows, started)
    publish(root, target, plan)
    import torch

    torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=world.CUDA_COUNT) as executor:
        canonical(COHORT, executor)


if __name__ == '__main__':
    main()
