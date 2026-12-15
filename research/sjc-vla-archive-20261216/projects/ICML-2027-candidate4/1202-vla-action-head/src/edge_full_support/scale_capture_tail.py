"""Capture the second FIT half on free host cores and score its first pair."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

from scale_capture import NODES, ROOT, admitted, key, sha, write_json


if __name__ == '__main__':
    if admitted() != NODES[0]:
        raise RuntimeError('This fallback is assigned to the allowed release node')
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) != 64 or len(set(os.environ['CUDA_VISIBLE_DEVICES'].split(','))) != 16:
        raise RuntimeError('The feeder expects 16 PPUs, 48 scorer cores and 16 capture cores')
    start = monotonic()
    folder = ROOT / 'work' / os.environ['COMPUTE_POOL_TASK']
    folder.mkdir(exist_ok=True, parents=True)
    path = Path(__file__).resolve().parent
    isolated = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                    MKL_NUM_THREADS='1', PYTHONFAULTHANDLER='1', PYTHONDONTWRITEBYTECODE='1')

    def capture_part(part):
        lane = part - 8
        mask = ','.join(map(str, cores[48+lane::8]))
        argv = ['taskset', '-c', mask, sys.executable, '-Bu', str(path / 'scale_capture.py'),
                'capture', '--part', str(part)]
        with (folder / f'{key(part)}.log').open('a') as sink:
            subprocess.run(argv, stdout=sink, stderr=subprocess.STDOUT, env=isolated, check=True)
        return key(part), sha(ROOT / key(part) / 'complete.json')

    with ThreadPoolExecutor(max_workers=8) as lanes:
        futures = [lanes.submit(capture_part, i) for i in range(8,16)]
        sources = [ROOT / key(i) / 'complete.json' for i in (8, 9)]
        while not all(source.is_file() for source in sources):
            for job in futures:
                if job.done():
                    job.result()
            if monotonic()-start > 600:
                raise TimeoutError('The release feeder has no complete first pair to score')
            sleep(.5)
        mask = ','.join(map(str, cores[:48]))
        subprocess.run(['taskset', '-c', mask, sys.executable, '-Bu', str(path / 'scale_capture_teacher.py'),
                        'launch', '--parts', '8', '9'], check=True)
        captured = dict(job.result() for job in futures)
    write_json(folder / 'complete.json', dict(status='accepted', seconds=monotonic()-start, captured=captured,
        soft={key(i):sha(ROOT / key(i) / 'teacher-complete.json') for i in (8,9)}))
