"""Run eight independent full-A CPU partitions inside one admitted CPU allocation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from scale_capture import NODES, ROOT, admitted, key, sha, write_json


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('half', type=int, choices=(0, 1))
    args = p.parse_args()
    if admitted() != NODES[args.half]:
        raise RuntimeError('Wrong JobId for this disjoint CPU half')
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 8:
        raise RuntimeError('Expected at least eight available CPU cores')
    folder = ROOT / 'work' / f'capture-half-{args.half}'
    folder.mkdir(exist_ok=True, parents=True)
    started = monotonic()
    source = Path(__file__).with_name('scale_capture.py')
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               CUDA_VISIBLE_DEVICES='', PYTHONFAULTHANDLER='1')

    def launch(pair):
        lane, part = pair
        mask = ','.join(map(str, cpus[lane::8]))
        with (folder / f'{key(part)}.log').open('a') as logfile:
            subprocess.run(['taskset', '-c', mask, sys.executable, '-Bu', str(source),
                            'capture', '--part', str(part)],
                           stdout=logfile, stderr=subprocess.STDOUT, env=env, check=True)
        return key(part), sha(ROOT / key(part) / 'complete.json')

    with ThreadPoolExecutor(max_workers=8) as groups:
        results = dict(groups.map(launch, enumerate(range(8*args.half, 8*(args.half+1)))))
    write_json(folder / 'complete.json', dict(status='accepted', half=args.half,
               scene_part_receipts_sha256=results, seconds=monotonic()-started))
