"""Render independent physical cameras on one allocated compute-pool node."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from run_vace import TASK


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    identifiers = [row['sample_id'] for row in rows]
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    jobs = [(seed, row) for seed in args.seeds for row in rows]
    if not all(devices) or len(devices) != len(set(devices)) or len(jobs) > len(devices):
        raise ValueError(f'Expected an allocated device for each render: {len(jobs)}, {devices}')
    if len(identifiers) != len(set(identifiers)):
        raise ValueError('Camera identifiers must be unique')
    root = TASK / 'records' / args.run
    root.mkdir(parents=True, exist_ok=True)
    processes = []
    for device, (seed, row) in zip(devices, jobs):
        key = f"{row['sample_id']}-seed{seed}"
        shard = root / (key + '.jsonl')
        shard.write_text(json.dumps(row, ensure_ascii=False) + '\n')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
        output = TASK/'data/vace' if seed == 42 else TASK/'data/vace-alternatives'/str(seed)
        with (root / (key + '.log')).open('a') as log:
            process = subprocess.Popen([sys.executable, '-B', '-u', str(TASK/'code/run_vace.py'),
                                        '--manifest', str(shard), '--seed', str(seed),
                                        '--output', str(output)], stdout=log, stderr=log, env=env)
        processes.append((key, process))
        print('CAMERA', key, 'device', device, 'pid', process.pid, flush=True)
    failures = {key: status for key, process in processes if (status := process.wait()) != 0}
    if failures:
        raise RuntimeError(f'Camera jobs failed: {failures}')


if __name__ == '__main__':
    main()
