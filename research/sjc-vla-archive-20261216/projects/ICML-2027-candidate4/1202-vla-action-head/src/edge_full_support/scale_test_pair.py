"""Evaluate both official NAVTEST metrics from the same frozen policy files."""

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
    if host not in ('dlc1y655hnd6ohva-master-0','dlch36bkb1sl1c3u-master-0') or os.environ.get('COMPUTE_POOL_NODE') != host:
        raise RuntimeError('Use one of the two admitted DLC CPU nodes')
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 72:
        raise RuntimeError('Two isolated 36-core CPU affinity sets are required')
    root = ROOT / 'evaluation' / args.group
    folder = root / 'TEST'
    freeze = root / 'design/freeze.json'
    exports = folder / 'exports.json'
    freeze_id, commands_id = sha(freeze), sha(exports)
    manifest = read(exports)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def run(item):
        version, lane = item
        mask = ','.join(map(str, lane))
        args_ = ['taskset', '-c', mask, sys.executable, '-Bu', str(Path(__file__).with_name('scale_eval.py')),
                 'score', '--group', args.group, '--role', 'TEST', '--protocol', version, '--workers', '34']
        with (folder / f'{version}-paired.log').open('a') as logfile:
            subprocess.run(args_, cwd=TASK, env=env, stdout=logfile, stderr=subprocess.STDOUT, check=True)
        path = folder / f'{version}-verified.json'
        receipt = read(path)
        native = read(folder / ('native-'+version) / 'complete.json')
        if (receipt['freeze'] != freeze_id or not native['full_split_covered'] or native['scenes'] != 12146
                or native['protocol'] != version or set(manifest['names']) != set(receipt['scores'])):
            raise ValueError(f'Official {version} does not match the frozen NAVTEST cohort and policies')
        return version, sha(path)

    with ThreadPoolExecutor(2) as workers:
        accepted = dict(workers.map(run, (('v1',cpus[:36]),('v2',cpus[36:]))))
    if sha(freeze) != freeze_id or sha(exports) != commands_id:
        raise ValueError('Frozen policies or export bytes changed during the official pair')
    write(folder / 'pair-complete.json', dict(status='accepted', scenes=12146, group=args.group,
          exports_sha256=commands_id, freeze_sha256=freeze_id, native_verified_sha256=accepted))
