"""Compare CPU World4Scorer to the four archived physical PPU predictions."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic

import numpy as np

from export import ROOT, REFERENCE, arrays, predict, read, teacher, write_arrays, write_json


def lane(root, threads):
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    fixture = read(REFERENCE / 'complete.json')
    tokens = fixture['tokens']
    rows = teacher.source_rows(tokens)
    loaded = teacher.initialise('cpu')
    predictions, _, _ = predict(rows, loaded, verify=True, inference_device='cpu')
    gpu = arrays(REFERENCE / 'teacher.npz', tokens)
    arrays_equal = {k: bool(np.array_equal(gpu[k], predictions[k])) for k in ('proposals', 'logits', 'selected')}
    paths_mae = float(np.abs(gpu['proposals'] - predictions['proposals']).max())
    logits_mae = float(np.abs(gpu['logits'] - predictions['logits']).max())
    warm_begin = monotonic()
    bench, prep, model = predict(rows * 2, loaded, verify=False, inference_device='cpu')
    warm_elapsed = monotonic() - warm_begin
    for key in ('proposals', 'logits', 'selected'):
        if not np.array_equal(bench[key][:len(rows)], predictions[key]):
            raise RuntimeError(f'CPU repeat changed {key}')
    path = root / f'{threads}-threads.npz'
    write_arrays(path, predictions)
    receipt = dict(threads=threads, cases=len(tokens), fixture_sha256=fixture['actual_array_sha256'],
                   official_both_predict_step=True, bitwise_equal=arrays_equal, proposals_max_abs=paths_mae,
                   logits_max_abs=logits_mae, coherent_selected_indices=arrays_equal['selected'],
                   warm_elapsed_s=warm_elapsed, warm_scenes=len(bench['tokens']),
                   warm_prepare_s=prep, warm_model_s=model, file_sha256=teacher.sha(path))
    write_json(path.with_suffix('.json'), receipt)
    print(receipt, flush=True)


def launch(root):
    if not socket.gethostname().startswith('dlc') or not os.environ.get('COMPUTE_POOL_TASK'):
        raise RuntimeError('CPU estimation must run in the real DLC queue allocation')
    cpus = sorted(os.sched_getaffinity(0))
    lanes = [1, 2, 4, 8]
    if len(cpus) < sum(lanes):
        raise RuntimeError('Need at least 15 host CPUs for the simultaneous lane benchmark')
    worker = []
    with ExitStack() as files:
        for t in lanes:
            pinnable, cpus = cpus[:t], cpus[t:]
            log = files.enter_context((root / f'{t}-threads.log').open('a'))
            command = ['taskset', '-c', ','.join(map(str, pinnable)), sys.executable, '-Bu', __file__,
                       str(root), '--threads', str(t)]
            worker.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                                   OMP_NUM_THREADS=str(t), MKL_NUM_THREADS=str(t), OPENBLAS_NUM_THREADS='1')))
        for t, proc in zip(lanes, worker, strict=True):
            if proc.wait():
                raise RuntimeError(f'CPU lane with {t} threads failed; see {root / f"{t}-threads.log"}')
    rates = []
    for t in lanes:
        row = read(root / f'{t}-threads.json')
        rate = row['warm_scenes'] / row['warm_elapsed_s']
        row.update(scenes_per_worker_second=rate, scenes_per_core_second=rate / t,
                   projected_5120_seconds_on_48_cores=5120 / (rate * (48 // t)))
        rates.append(row)
    ok = [r for r in rates if r['coherent_selected_indices'] and r['proposals_max_abs'] <= 2e-5
          and r['logits_max_abs'] <= 2e-4]
    outcome = dict(status='measured', node=socket.gethostname(), lanes=rates, numeric_tolerance=dict(
                   selected='bitwise', proposals_abs=2e-5, logits_abs=2e-4),
                   eligible_fast_cpu_threads=[r['threads'] for r in ok if r['projected_5120_seconds_on_48_cores'] <= 900])
    write_json(root / 'cpu-vs-ppu.json', outcome)
    print(outcome, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--threads', type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(ROOT.resolve()):
        parser.error('Use the project teacher export directory')
    root.mkdir(parents=True, exist_ok=True)
    if args.threads:
        lane(root, args.threads)
    else:
        launch(root)


if __name__ == '__main__':
    main()
