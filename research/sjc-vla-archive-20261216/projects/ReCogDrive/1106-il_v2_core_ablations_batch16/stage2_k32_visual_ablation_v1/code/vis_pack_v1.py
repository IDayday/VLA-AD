"""CPU-only deterministic spatial packing of already accepted raw vision.

Four independent output shards. No original G/A, VLM or scoring labels run here.
"""
from vis_common_v1 import *
import argparse
import resource
import time


def pack(shard, limit=0):
    import numpy as np
    import torch
    from vis_model_v1 import pool_raw
    torch.set_num_threads(1)
    meta = read(NV / 'resources/DATA.json')
    ids = list(range(shard, 115434, 4))
    if limit:
        ids = ids[:limit]
    scope = 'DSW' if limit else 'formal'
    folder = ROOT / f'cache/pooled_v1/{scope}/shard{shard:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    assert not (folder / 'COMPLETE.json').exists()
    path = folder / 'POOLED.npy'
    assert not path.exists()
    values = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint16, shape=(len(ids), 576, 1024))
    start = time.perf_counter(); cpu = time.process_time(); logical_raw = 0
    digest = hashlib.sha256()
    for j, index in enumerate(ids):
        token = meta['rows'][index]['token']
        case = read(RAW / 'cases' / token / 'COMPLETE.json')
        assert case['index'] == index and case['token'] == token
        assert case['shape'] == [9, 1024, 1024] and case['bridge_bit_exact']
        digest.update(json.dumps(dict(index=index, token=token, raw=case['raw']), sort_keys=True).encode())
        with np.load(case['raw']['path']) as source:
            raw = source['raw']
            assert raw.dtype == np.uint16 and raw.shape == (9, 1024, 1024)
            logical_raw += raw.nbytes
            pooled = pool_raw(torch.from_numpy(raw.copy())).view(torch.uint16).numpy()
        assert np.isfinite(torch.from_numpy(pooled.copy()).view(torch.bfloat16).float().numpy()).all()
        values[j] = pooled
        if j % 100 == 0 or j + 1 == len(ids):
            values.flush()
            save(folder / 'LIVE.json', dict(time=stamp(), done=j+1, total=len(ids)), replace=True)
            progress(j+1, len(ids), 'VIS_spatial_CPU_pack')
    values.flush(); del values
    artifact = ref(path)
    seconds = time.perf_counter() - start
    save(folder / 'COMPLETE.json', dict(status='PASS_VISUAL_SPATIAL_SHARD', time=stamp(), shard=shard,
        scenes=len(ids), index_first=ids[0], index_stride=4, result=artifact,
        source_raw=ref(RAW / 'COMPLETE.json'), row_source_manifest_digest=digest.hexdigest(),
        shape=[len(ids), 576, 1024], dtype='BF16_uint16', CPU_only=True, allocated_GPU_count=0,
        wall_seconds=seconds, actual_process_CPU_seconds=time.process_time()-cpu,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        raw_logical_bytes_read=logical_raw, output_bytes=path.stat().st_size,
        no_original_model_or_scorer_executed=True, engineering_only=bool(limit)))
    print('VISUAL_SPATIAL_PACK_PASS', shard, len(ids), seconds, flush=True)


def merge():
    import numpy as np
    rows = [read(ROOT / f'cache/pooled_v1/formal/shard{s:02d}/COMPLETE.json') for s in range(4)]
    for s, row in enumerate(rows):
        assert row['status'] == 'PASS_VISUAL_SPATIAL_SHARD' and not row['engineering_only']
        assert row['shard'] == s and row['scenes'] == len(range(s, 115434, 4))
        assert row['result'] == ref(row['result']['path'])
        a = np.load(row['result']['path'], mmap_mode='r')
        assert a.shape == (row['scenes'], 576, 1024) and a.dtype == np.uint16
    save(ROOT / 'cache/pooled_v1/COMPLETE.json', dict(status='PASS_FULL_CURRENT_FRONT_RAW_SPATIAL_PACK',
        time=stamp(), scenes=sum(r['scenes'] for r in rows), shards=[r['result'] for r in rows],
        source_raw=ref(RAW / 'COMPLETE.json'), pooled_shape=[576, 1024],
        CPU_only=True, original_visual_identity_gate_separate=True,
        no_labels_or_original_G_A_rerun=True))
    print('VISUAL_FULL_SPATIAL_PACK_PASS', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['pack', 'merge'])
    p.add_argument('--shard', type=int, choices=range(4), default=0); p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    pack(a.shard, a.limit) if a.action == 'pack' else merge()
