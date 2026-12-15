"""Run the unchanged scale DESIGN protocols concurrently inside one CPU allocation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import subprocess
import sys

from scale_data import ROOT, TASK, read, sha, write


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=('base','aux'))
    args = parser.parse_args()
    host = socket.gethostname()
    if host != 'dlc1y655hnd6ohva-master-0' or os.environ.get('COMPUTE_POOL_NODE') != host:
        raise RuntimeError('This DESIGN CPU pair is bound to the admitted G2 node')
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 72:
        raise RuntimeError('Expected two independent 36-core CPU affinity masks')
    folder = ROOT / 'evaluation' / args.group / 'design'
    source = folder / 'exports.json'
    identity = sha(source)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def evaluate(item):
        method, pinned = item
        mask = ','.join(map(str, pinned))
        argv = ['taskset', '-c', mask, sys.executable, '-Bu', str(Path(__file__).with_name('scale_eval.py')),
                'score', '--group', args.group, '--role', 'design', '--protocol', method, '--workers', '34']
        with (folder / f'native-{method}-paired.log').open('a') as output:
            subprocess.run(argv, cwd=TASK, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
        accepted = folder / ('native-' + method) / 'complete.json'
        receipt = read(accepted)
        if receipt['protocol'] != method or receipt['split'] != 'TRAIN' or receipt['scenes'] != 6843:
            raise ValueError('Expected all native DESIGN rows for the source-bound group')
        return method, sha(accepted)

    with ThreadPoolExecutor(2) as workers:
        signed = dict(workers.map(evaluate, (('v1',cpus[:36]),('v2',cpus[36:]))))
    if sha(source) != identity:
        raise ValueError('The same DESIGN commands must bind both protocols')
    write(folder / 'paired-acceptance.json', dict(status='accepted', rows=6843, group=args.group,
          shared_commands_sha256=identity, native_receipts=signed))
