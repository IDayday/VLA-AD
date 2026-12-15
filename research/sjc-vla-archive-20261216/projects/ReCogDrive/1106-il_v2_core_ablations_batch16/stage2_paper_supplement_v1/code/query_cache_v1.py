"""Frozen native trajectory encoding once; reusable by matched per-noise scorers."""
from pathlib import Path
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import numpy as np
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
sys.path[:0] = [str(B16 / 'frozen/train_v1'), '/mnt/workspace/compute-pool']


def feedback(name):
    if name == 'S201_NORMAL':
        return Path(read(B16 / 'resources/NEW_BASELINE.json')['feedback']['path'])
    assert name == 'BASE33'
    return B16 / 'feedback/S2/S202_BASE33/K32/merged/v1/L0/COMPLETE.json'


def run_rank(args):
    import b13_common
    b13_common.TASKROOT = ROOT; b13_common.environment(f'query_cache/{args.name}/{args.scope}/{args.rank}', 'drivor')
    import torch
    from b8s2_model_v1 import native_parts
    torch.set_num_threads(1); torch.manual_seed(20261027)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    parts, _ = native_parts(); position = parts['position'].cuda().eval().requires_grad_(False)
    import hashlib
    digest = hashlib.sha256()
    for key, value in sorted(position.state_dict().items()):
        digest.update(key.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    baseline = read(B16 / 'resources/NEW_BASELINE.json')
    expected = read(Path(baseline['scorer']['path']).parents[1] / 'INITIALIZATION.json')['frozen_hashes']['position']
    assert digest.hexdigest() == expected
    source = feedback(args.name); source_record = read(source)
    plans = np.load(source_record['arrays']['trajectories'], mmap_mode='r')
    assert plans.shape == (115434, 33, 5, 8, 3)
    metadata = read(B16.parent / '1102-navsim_v2_epdms_evaluation/resources/DATA.json')
    if args.scope == 'DSW':
        assert socket.gethostname().startswith('dsw-') and torch.cuda.device_count() == 1
        blocks = [np.asarray(metadata['indices']['TRAIN'][:3])]
    elif args.scope == 'real16':
        ids = np.asarray(metadata['indices']['TRAIN'][:128])[args.rank::args.world]
        blocks = [ids]
    else:
        blocks = [np.arange(start, min(start+256, 115434)) for start in range(0, 115434, 256)][args.rank::args.world]
    ids = np.concatenate(blocks)
    folder = ROOT / f'cache/query/{args.name}/{args.scope}/rank{args.rank:02d}'
    folder.mkdir(parents=True, exist_ok=False)
    index_file = folder / 'indices.npy'; np.save(index_file, ids)
    output = folder / 'queries.npy'
    queries = np.lib.format.open_memmap(output, mode='w+', dtype=np.float32, shape=(len(ids), 5, 33, 256))
    offset = 0; max_error = 0.
    with torch.inference_mode():
        for indices in blocks:
            value = np.asarray(plans[indices], np.float32)
            for noise in range(5):
                trajectory = torch.tensor(value[:, :, noise], device='cuda')
                result = position(trajectory.flatten(2))
                assert result.shape == (len(indices), 33, 256) and torch.isfinite(result).all()
                queries[offset:offset+len(indices), noise] = result.cpu().numpy()
                if args.scope == 'DSW':
                    for candidate in [0, 1, 32]:
                        single = position(trajectory[:1, candidate:candidate+1].flatten(2))
                        max_error = max(max_error, float(abs(single-result[:1, candidate:candidate+1]).max()))
            offset += len(indices)
            if args.scope != 'DSW':
                live = folder / 'LIVE.json'; temp = live.with_suffix('.tmp')
                temp.write_text(json.dumps(dict(done=offset, total=len(ids)))+'\n'); os.replace(temp, live)
    queries.flush(); assert offset == len(ids) and max_error < 1e-4
    save(folder / 'COMPLETE.json', dict(
        status='COMPLETE_B16_S2_FROZEN_QUERY_CACHE_RANK', name=args.name, scope=args.scope,
        rank=args.rank, world=args.world, indices=ref(index_file), queries=ref(output),
        rows=len(ids), shape=list(queries.shape), dtype='float32',
        source_feedback=ref(source), frozen_position_hash=digest.hexdigest(),
        physical_device=os.environ.get('S2_QUERY_DEVICE', 'DSW'),
        all_five_actual_noise_trajectories=True, no_trainable_parameters=True,
        pointwise_batch_roundoff_max=max_error, not_an_online_timing_input=True))
    print('QUERY_CACHE_RANK_COMPLETE', args.name, args.scope, args.rank, len(ids), flush=True)


def accept(args):
    rows = [read(ROOT / f'cache/query/{args.name}/{args.scope}/rank{rank:02d}/COMPLETE.json') for rank in range(args.world)]
    assert len({row['physical_device'] for row in rows}) == args.world
    assert len({row['frozen_position_hash'] for row in rows}) == 1
    indices = np.concatenate([np.load(row['indices']['path']) for row in rows])
    assert len(np.unique(indices)) == len(indices)
    if args.scope == 'formal': assert np.array_equal(np.sort(indices), np.arange(115434))
    else: assert len(indices) == 128
    DSW = read(ROOT / f'cache/query/{args.name}/DSW/rank00/COMPLETE.json')
    reference = np.load(DSW['queries']['path'], mmap_mode='r')
    wanted = np.load(DSW['indices']['path'])
    found = {}; max_error = 0.
    for row in rows:
        ids = np.load(row['indices']['path']); values = np.load(row['queries']['path'], mmap_mode='r')
        assert values.shape == (len(ids), 5, 33, 256) and np.isfinite(values).all()
        for index in wanted:
            locations = np.flatnonzero(ids == index)
            if len(locations): found[int(index)] = values[locations[0]].copy()
    for j, index in enumerate(wanted):
        error = float(abs(found[int(index)] - reference[j]).max()); assert error < 1e-4
        max_error = max(max_error, error)
    save(ROOT / f'cache/query/{args.name}/{args.scope}/COMPLETE.json', dict(
        status='PASS_B16_S2_ACTUAL_FIVE_NOISE_QUERY_CACHE', name=args.name, scope=args.scope,
        ranks=rows, scenes=len(indices), world=args.world, source_feedback=rows[0]['source_feedback'],
        frozen_position_hash=rows[0]['frozen_position_hash'],
        DSW_matching_max_error=max_error, source_G_trajectories_not_predicted=True,
        only_offline_training_cache_not_latency_inputs=True))
    print('QUERY_CACHE_ACCEPTED', args.name, args.scope, len(indices), flush=True)


def launch(args):
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(','); assert len(devices) == args.world == 16
    folder = ROOT / f'cache/query/{args.name}/{args.scope}/launcher'; folder.mkdir(parents=True, exist_ok=False)
    jobs = []
    from poollib.monitor import progress
    try:
        for rank, device in enumerate(devices):
            log = (folder / f'rank{rank:02d}.log').open('x')
            cmd = [sys.executable, '-u', '-B', Path(__file__), 'rank', '--name', args.name,
                   '--scope', args.scope, '--rank', str(rank), '--world', '16']
            jobs.append((subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=device, S2_QUERY_DEVICE=device),
                                          stdout=log, stderr=subprocess.STDOUT), log, rank))
        while any(child.poll() is None for child, _, _ in jobs):
            failures = [(rank, child.returncode) for child, _, rank in jobs if child.poll() not in [None, 0]]
            if failures: raise RuntimeError(failures)
            done = 0; total = 128 if args.scope == 'real16' else 115434
            for _, _, rank in jobs:
                base = ROOT / f'cache/query/{args.name}/{args.scope}/rank{rank:02d}'
                if (base / 'COMPLETE.json').exists(): done += read(base / 'COMPLETE.json')['rows']
                elif (base / 'LIVE.json').exists(): done += read(base / 'LIVE.json')['done']
            progress(done, total, 'S2_frozen_query_encoding'); time.sleep(10)
        assert all(child.returncode == 0 for child, _, _ in jobs)
    finally:
        for child, _, _ in jobs:
            if child.poll() is None: child.terminate()
        for child, log, _ in jobs: child.wait(); log.close()
    accept(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['rank', 'launch', 'accept'])
    parser.add_argument('--name', choices=['S201_NORMAL', 'BASE33'], required=True)
    parser.add_argument('--scope', choices=['DSW', 'real16', 'formal'], default='formal')
    parser.add_argument('--rank', type=int, default=0); parser.add_argument('--world', type=int, default=16)
    args = parser.parse_args(); {'rank':run_rank,'launch':launch,'accept':accept}[args.action](args)
