"""Extract and verify task-local spatial InternViT features from NAVTRAIN."""

import argparse
import json
from pathlib import Path
import os
import shutil
import tempfile
import time

import numpy as np

from vlm_prefix import configure_runtime, WEIGHT_SHA256


def extract(args, rank, world):
    import torch

    from spatial_vlm import CALIB_SIZE, CHANNELS, GRID, SpatialEncoder, observed_camera
    from vlm_adapt_data import Panel
    from vlm_extract import checked_document, file_digest

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = Panel(args.panel)
    indices = source.local_rows(world, rank)
    destination = args.out / f'rank-{rank:02d}'
    identity = {'panel': args.panel, 'panel_sha256': source.panel_sha256, 'manifest_sha256': source.manifest_sha256,
                'weights_sha256': WEIGHT_SHA256, 'runtime': str(torch.__version__),
                'extract_code_sha256': file_digest(Path(__file__)),
                'encode_code_sha256': file_digest(Path(__file__).with_name('spatial_vlm.py')),
                'rank': rank, 'world': world, 'indices': indices.tolist(), 'tokens': [source.tokens[i] for i in indices]}
    if destination.is_dir():
        if json.loads((destination / 'PASS.json').read_text())['identity'] != identity:
            raise ValueError('Existing extraction rank has another provenance')
        return
    model = SpatialEncoder(f'cuda:{rank}')
    temporary = Path(tempfile.mkdtemp(prefix=f'.{destination.name}.', dir=args.out))
    started = time.monotonic()
    try:
        grid = np.lib.format.open_memmap(temporary / 'grid.npy', mode='w+', dtype=np.float16,
                                        shape=(len(indices), *GRID, CHANNELS))
        calibration = np.lib.format.open_memmap(temporary / 'calibration.npy', mode='w+', dtype=np.float32,
                                               shape=(len(indices), CALIB_SIZE))
        layouts = set()
        for offset, index in enumerate(indices):
            image, parameters = observed_camera(source.rows[index])
            row, layout = model.encode(image)
            if not np.isfinite(row).all():
                raise ValueError(f'Nonfinite InternViT grid at {source.tokens[index]}')
            grid[offset] = row
            calibration[offset] = parameters
            layouts.add(tuple(layout))
            if (offset + 1) % 100 == 0:
                print(json.dumps({'rank':rank,'completed':offset+1,'total':len(indices),
                                  'seconds':time.monotonic()-started}), flush=True)
        grid.flush()
        calibration.flush()
        checked_document(temporary / 'PASS.json', {
            'status':'PASS','identity':identity,'layouts':sorted(layouts),'seconds':time.monotonic()-started,
            'device_peak':torch.cuda.max_memory_allocated(rank),
        })
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def read_rank(root, source, rank, world):
    from spatial_vlm import CALIB_SIZE, CHANNELS, GRID

    path = root / f'rank-{rank:02d}'
    receipt = json.loads((path / 'PASS.json').read_text())
    identity = receipt['identity']
    expected = source.local_rows(world, rank)
    if (receipt['status'] != 'PASS' or identity['panel_sha256'] != source.panel_sha256
            or identity['manifest_sha256'] != source.manifest_sha256 or identity['weights_sha256'] != WEIGHT_SHA256
            or identity['rank'] != rank or identity['world'] != world or identity['indices'] != expected.tolist()
            or identity['tokens'] != [source.tokens[i] for i in expected]):
        raise ValueError(f'Wrong spatial cache population at {path}')
    grid = np.load(path / 'grid.npy', mmap_mode='c', allow_pickle=False)
    calibration = np.load(path / 'calibration.npy', mmap_mode='c', allow_pickle=False)
    if (grid.shape != (len(expected), *GRID, CHANNELS) or grid.dtype != np.float16
            or calibration.shape != (len(expected), CALIB_SIZE) or calibration.dtype != np.float32):
        raise ValueError(f'Wrong native vision or calibration shape at {path}')
    return expected, grid, calibration, receipt


def verify(args):
    from pack_labels import atomic_json
    from vlm_adapt_data import Panel

    source = Panel(args.panel)
    ranks = []
    population = []
    bytes_on_disk = 0
    for rank in range(args.world):
        indices, grid, calibration, receipt = read_rank(args.out, source, rank, args.world)
        population.extend(indices.tolist())
        ranks.append(receipt)
        bytes_on_disk += grid.nbytes + calibration.nbytes
    if sorted(population) != list(range(len(source.tokens))):
        raise ValueError('Duplicate or missing InternViT rows')
    atomic_json(args.out / 'PASS.json', {'status':'PASS','panel':args.panel,'rows':len(population),
                'world':args.world,'panel_sha256':source.panel_sha256,'bytes':bytes_on_disk,
                'slowest_rank_extract_s':max(r['seconds'] for r in ranks),
                'peak_bytes_per_device':[r['device_peak'] for r in ranks]})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('extract','verify'))
    p.add_argument('--panel', choices=('TRAIN','TRAIN-20k','TRAIN-4k','TUNE-dev'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--world', type=int, default=16)
    a = p.parse_args()
    if a.mode == 'verify':
        verify(a)
    else:
        rank = int(os.environ.get('LOCAL_RANK', 0))
        world = int(os.environ.get('WORLD_SIZE', 1))
        if not 0 <= rank < world or world != a.world:
            raise ValueError('Extraction started outside the admitted device allocation')
        a.out.mkdir(parents=True, exist_ok=True)
        configure_runtime(a.out / 'runtime' / f'rank-{rank:02d}')
        extract(a, rank, world)


if __name__ == '__main__':
    main()
