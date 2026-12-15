"""Export strict-causal NavHard Edge observations with lossless 17-byte scene keys."""

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
from time import monotonic, process_time, sleep

import numpy as np

from extract import FRAME_ORDER, HERE, RUNTIME, SPECS, digest, identity, read, save
from g2_handoff import G2_PYTHON, NODE


SOURCE = RUNTIME / 'navhard-observation-index'
REFERENCES = RUNTIME / 'navhard-dsw-reference'
RELEASE_PY = '/mnt/workspace/Alpamayo/public/envs/alpamayo-drivers-ppu22/bin/python'
SHAPES = {**SPECS, 'token': ('S17', ())}
LABEL = 'alpamayo2-edge-navhard-causal-spatial-s17-v1'
DEVICES = 16
CHUNK = 24


def locations(variant):
    return RUNTIME / f'{variant}-navhard/NAVHARD'


def accepted_source():
    path = SOURCE / 'locators.json'
    receipt = read(SOURCE / 'complete.json')
    if receipt['status'] != 'accepted' or receipt['count'] != 5912 or receipt['groups'] != 225:
        raise ValueError('Expected frozen NavHard inputs spanning all 225 groups')
    if receipt['files'][str(path)] != digest(path) or receipt['key_lengths'] != {'16': 450, '17': 5462}:
        raise ValueError('NavHard observations or lossless identity lengths changed')
    return read(path)


def prepare(variant):
    root = locations(variant)
    root.mkdir(parents=True, exist_ok=True)
    cases = accepted_source()
    ref_path = REFERENCES / f'{variant}.npz'
    with np.load(ref_path, allow_pickle=False) as ref:
        indices = ref['index'].tolist()
        if ref['token'].dtype != np.dtype('S17') or ref['token'].tolist() != [cases[i]['token'].encode() for i in indices]:
            raise ValueError('Physical DSW reference does not preserve NavHard keys')
    sorted_rows = sorted(cases, key=lambda r: (r['raw_path'], r['frame_index'], r['token']))
    keys = ('model.py',) if variant == 'release' else ('model.py', 'sft.py', 'sft_contract.py')
    plans = []
    for i, begin in enumerate(range(0, len(sorted_rows), CHUNK)):
        rows = sorted_rows[begin:begin + CHUNK]
        path = root / f'chunk{i:05d}.json'
        save(path, rows)
        plans.append(dict(name=path.stem, count=len(rows), sha256=digest(path)))
    model = 'release' if variant == 'release' else 'sft-g2-e004'
    save(root / 'plan.json', dict(format=LABEL, split='NAVHARD', count=len(cases), chunks=plans,
         groups=225, checkpoint=identity(model), sources={k: digest(HERE / k) for k in keys},
         observation_sha256=digest(SOURCE / 'locators.json'), dsw_reference_sha256=digest(ref_path),
         dsw_cases=[cases[i] for i in indices], feature_shape=[132, 2048], dtype='bfloat16', token_dtype='S17'))


def checked_plan(variant):
    root = locations(variant)
    plan = read(root / 'plan.json')
    if (plan['format'] != LABEL or plan['observation_sha256'] != digest(SOURCE / 'locators.json')
            or plan['dsw_reference_sha256'] != digest(REFERENCES / f'{variant}.npz')
            or any(digest(HERE / k) != v for k, v in plan['sources'].items())):
        raise ValueError('NavHard model source or causal manifest changed')
    return plan


def chunk_cases(root, info):
    path = root / f"{info['name']}.json"
    if digest(path) != info['sha256']:
        raise ValueError(f'Changed NavHard observation fragment: {path}')
    rows = read(path)
    if len(rows) != info['count']:
        raise ValueError(f'Changed NavHard chunk length: {path}')
    return rows


def verify_chunk(path, sha, item, rows):
    receipt = read(path / 'complete.json')
    if (receipt['count'] != item['count'] or receipt['rows_sha256'] != item['sha256']
            or receipt['plan_sha256'] != sha or set(receipt['files']) != SHAPES.keys()):
        raise ValueError(f'Wrong complete NavHard chunk: {path}')
    for key, (dtype, shape) in SHAPES.items():
        file = path / f'{key}.npy'
        if digest(file) != receipt['files'][key]:
            raise ValueError(f'Corrupt NavHard payload: {file}')
        values = np.load(file, mmap_mode='r', allow_pickle=False)
        if values.dtype != np.dtype(dtype) or values.shape != (len(rows), *shape):
            raise ValueError(f'Wrong NavHard payload shape or dtype: {file}')
        if key == 'token':
            np.testing.assert_array_equal(values, [r['token'].encode() for r in rows])
        elif key == 'index':
            np.testing.assert_array_equal(values, [r['index'] for r in rows])
        elif key == 'camera' and not (values == FRAME_ORDER).all():
            raise ValueError(f'Unexpected physical view order: {file}')
    return receipt


def worker(variant, rank, world):
    import torch

    torch.set_num_threads(1)
    root = locations(variant)
    plan = checked_plan(variant)
    sha = digest(root / 'plan.json')
    if identity(plan['checkpoint']['variant']) != plan['checkpoint']:
        raise ValueError('Frozen NavHard checkpoint identity changed')
    if variant == 'release':
        from model import EdgeFeatures
        model = EdgeFeatures()
    else:
        from sft import SFTFeatures
        model = SFTFeatures()
    device = torch.cuda.get_device_properties(0)
    physical = str(device.uuid)
    ref_path = REFERENCES / f'{variant}.npz'
    gate_dir = root / 'gate'
    if rank < DEVICES:
        n = rank % len(plan['dsw_cases'])
        row = plan['dsw_cases'][n]
        candidate = model.forward(model.prepare(row))
        with np.load(ref_path, allow_pickle=False) as reference:
            for key, value in candidate.items():
                np.testing.assert_array_equal(value, reference[key][n], err_msg=f'{row["token"]} {key}')
        save(gate_dir / f'{rank:02d}.json', dict(plan_sha256=sha, device=physical, token=row['token'], equal=True))
    marker = gate_dir / 'accepted.json'
    timeout = monotonic() + 180
    while not marker.is_file():
        if monotonic() >= timeout:
            raise TimeoutError('Waiting for real 16-card NavHard equality gate')
        sleep(.4)
    if read(marker)['plan_sha256'] != sha:
        raise ValueError('Stale NavHard gate')
    for item in plan['chunks'][rank::world]:
        rows = chunk_cases(root, item)
        target = root / item['name']
        with (root / f".{item['name']}.lock").open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.is_dir():
                verify_chunk(target, sha, item, rows)
                continue
            start, cpu = monotonic(), process_time()
            output = {k: np.empty((len(rows), *shape), dtype=dtype) for k, (dtype, shape) in SHAPES.items()}
            for i, row in enumerate(rows):
                output['token'][i] = row['token'].encode()
                output['index'][i] = row['index']
                for key, value in model.forward(model.prepare(row)).items():
                    output[key][i] = value
            stage = Path(tempfile.mkdtemp(dir=root, prefix=f".{item['name']}-"))
            try:
                hashes = {}
                for k, array in output.items():
                    file = stage / f'{k}.npy'
                    np.save(file, array, allow_pickle=False)
                    hashes[k] = digest(file)
                save(stage / 'complete.json', dict(count=len(rows), plan_sha256=sha, rows_sha256=item['sha256'], files=hashes,
                     device_uuid=physical, elapsed_s=monotonic() - start, cpu_s=process_time() - cpu))
                stage.rename(target)
            finally:
                if stage.exists():
                    shutil.rmtree(stage)
            print(item['name'], len(rows), monotonic() - start, flush=True)


def launch(variant):
    if socket.gethostname() != NODE or os.environ.get('COMPUTE_POOL_TASK') != f'c4-1202-edge-{variant}-navhard-features-v1':
        raise RuntimeError('Expected the explicitly bound NavHard GPU job')
    root = locations(variant)
    plan = checked_plan(variant)
    sha = digest(root / 'plan.json')
    cpus = sorted(os.sched_getaffinity(0))
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    lanes = 4 if variant == 'release' else 2
    world = DEVICES * lanes
    if len(set(devices)) != DEVICES or len(cpus) < world:
        raise RuntimeError('CPU affinity or physical PPU count is insufficient for NavHard extraction')
    gate = root / 'gate'
    logs = root / 'logs'
    gate.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    begin = monotonic()
    processes = {}
    with ExitStack() as streams:
        try:
            for rank in range(world):
                cpu_list = ','.join(map(str, cpus[rank::world]))
                f = streams.enter_context((logs / f'{rank:02d}.log').open('a'))
                command = ['taskset', '-c', cpu_list, str(G2_PYTHON) if variant == 'sft-g2' else RELEASE_PY,
                           '-Bu', __file__, 'worker', variant, '--rank', str(rank), '--world', str(world)]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank % DEVICES], HF_HUB_OFFLINE='1',
                           TRANSFORMERS_OFFLINE='1', HF_HUB_CACHE='/mnt/workspace/Alpamayo/public/models/hf/hub',
                           HF_HOME=str(RUNTIME / 'cache/hf'), XDG_CACHE_HOME=str(RUNTIME / 'cache'),
                           PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                processes[rank] = subprocess.Popen(command, env=env, stderr=subprocess.STDOUT, stdout=f)
            while processes:
                for rank, proc in list(processes.items()):
                    rc = proc.poll()
                    if rc is not None:
                        if rc:
                            raise RuntimeError(f'NavHard rank {rank} failed; see {logs / f"{rank:02d}.log"}')
                        del processes[rank]
                marker = gate / 'accepted.json'
                paths = [gate / f'{i:02d}.json' for i in range(DEVICES)]
                if not marker.is_file() and all(p.is_file() for p in paths):
                    rec = [read(p) for p in paths]
                    active = {item['device'] for item in rec}
                    if len(active) != DEVICES or any(item['plan_sha256'] != sha or not item['equal'] for item in rec):
                        raise RuntimeError('Wrong real NavHard gate coverage or array parity')
                    save(marker, dict(status='accepted', plan_sha256=sha, devices=sorted(active), tested=len(rec)))
                if processes:
                    sleep(.5)
        finally:
            for proc in processes.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in processes.values():
                proc.wait()
    verified, identities, used = [], {}, set()
    for item in plan['chunks']:
        cases = chunk_cases(root, item)
        path = root / item['name']
        receipt = verify_chunk(path, sha, item, cases)
        used.add(receipt['device_uuid'])
        verified.append(dict(name=item['name'], count=len(cases), sha256=digest(path / 'complete.json')))
        for row in cases:
            if row['token'] in identities:
                raise RuntimeError('Duplicate NavHard token after extraction')
            identities[row['token']] = row['index']
    if identities != {r['token']: r['index'] for r in accepted_source()} or len(used) != DEVICES:
        raise RuntimeError('Final NavHard output differs from the frozen causal roster')
    result = dict(status='accepted', format=LABEL, count=len(identities), groups=225, token_dtype='S17',
                  plan_sha256=sha, devices=sorted(used), chunks=verified, elapsed_s=monotonic() - begin)
    save(root / 'complete.json', result)
    print({k: v for k, v in result.items() if k != 'chunks'}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'launch', 'worker'))
    parser.add_argument('variant', choices=('release', 'sft-g2'))
    parser.add_argument('--rank', type=int)
    parser.add_argument('--world', type=int)
    opt = parser.parse_args()
    if opt.command == 'worker':
        worker(opt.variant, opt.rank, opt.world)
    else:
        {'plan': prepare, 'launch': launch}[opt.command](opt.variant)


if __name__ == '__main__':
    main()
