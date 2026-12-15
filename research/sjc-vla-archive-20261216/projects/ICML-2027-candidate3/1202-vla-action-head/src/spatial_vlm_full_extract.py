"""Backfill only missing spatial observations and seal full populations."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from vlm_prefix import configure_runtime


def extract(a, source, rank):
    import torch

    from spatial_vlm import CALIB_SIZE, CHANNELS, GRID, SpatialEncoder
    from vlm_extract import checked_document, file_digest

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f'rank-{rank:02d}'
    identity = source.identity(rank)
    provenance = {path: file_digest(Path(__file__).with_name(path)) for path in
                  ('spatial_vlm_full_extract.py','spatial_vlm_full_data.py','spatial_vlm.py','vlm_prefix.py')}
    if out.is_dir():
        old = json.loads((out / 'PASS.json').read_text())
        if old['identity'] != identity or old['code'] != provenance:
            raise ValueError('Previously saved shard provenance changed')
        return
    model = SpatialEncoder(f'cuda:{rank}')
    temporary = Path(tempfile.mkdtemp(dir=a.out, prefix=f'.{out.name}.'))
    start = time.monotonic()
    try:
        indices = identity['indices']
        grid = np.lib.format.open_memmap(temporary / 'grid.npy',mode='w+',dtype=np.float16,
                                        shape=(len(indices),*GRID,CHANNELS))
        calibration = np.lib.format.open_memmap(temporary / 'calibration.npy',mode='w+',dtype=np.float32,
                                               shape=(len(indices),CALIB_SIZE))
        layouts = set()
        for offset, index in enumerate(indices):
            image, calibration[offset] = source.camera(index)
            value, layout = model.encode(image)
            if not np.isfinite(value).all():
                raise ValueError(f'Nonfinite tower output for {source.tokens[index]}')
            grid[offset] = value
            layouts.add(tuple(layout))
            if (offset + 1) % 128 == 0:
                print(json.dumps({'panel':a.panel,'rank':rank,'completed':offset+1,'total':len(indices),
                                  'seconds':time.monotonic()-start}),flush=True)
        grid.flush()
        calibration.flush()
        checked_document(temporary / 'PASS.json', {'status':'PASS','identity':identity,'code':provenance,
                         'layouts':sorted(layouts),'seconds':time.monotonic()-start,
                         'peak_device_bytes':torch.cuda.max_memory_allocated(rank)})
        temporary.rename(out)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def verify(a, source):
    from pack_labels import atomic_json
    from spatial_vlm_full_data import CACHE_WORLD, read_new_rank

    found = set(source.reused)
    receipts = []
    bytes_stored = 0
    for rank in range(CACHE_WORLD):
        indices, grid, calibration, proof = read_new_rank(a.out,source,rank)
        current = set(indices.tolist())
        if found & current or len(current) != len(indices):
            raise ValueError('Some scenes were extracted again')
        found.update(current)
        bytes_stored += grid.nbytes + calibration.nbytes
        receipts.append(proof)
    if found != set(range(len(source.tokens))):
        raise ValueError('Incomplete full observation coverage')
    atomic_json(a.out / 'PASS.json', {'status':'PASS','plan':source.plan(),'new_cache_bytes':bytes_stored,
                'new_cache_world':CACHE_WORLD,'rank_peak_bytes':[r['peak_device_bytes'] for r in receipts],
                'slowest_rank_extract_seconds':max(r['seconds'] for r in receipts),
                'contains_supervision':False})
    print(json.dumps(source.plan()), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('plan','extract','verify'))
    p.add_argument('--panel',choices=('TRAIN','TUNE','TEST','NAVHARD'),required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    rank = int(os.environ.get('LOCAL_RANK',0))
    if a.command == 'extract':
        configure_runtime(a.out / 'runtime' / f'rank-{rank:02d}')
    from spatial_vlm_full_data import CACHE_WORLD, ObservationPanel

    source = ObservationPanel(a.panel)
    if a.command == 'plan':
        from pack_labels import atomic_json
        a.out.mkdir(parents=True,exist_ok=True)
        atomic_json(a.out / f'{a.panel}.json',source.plan())
        print(json.dumps(source.plan()),flush=True)
    elif a.command == 'verify':
        verify(a,source)
    else:
        if int(os.environ.get('WORLD_SIZE',1)) != CACHE_WORLD:
            raise ValueError('Full extraction requires the verified 16-device allocation')
        extract(a,source,rank)


if __name__ == '__main__':
    main()
