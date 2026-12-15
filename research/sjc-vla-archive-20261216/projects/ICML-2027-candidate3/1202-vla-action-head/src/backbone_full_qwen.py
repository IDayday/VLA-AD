"""Assemble future full TRAIN Qwen features for the same clean-head trainer."""

import argparse
from pathlib import Path

import numpy as np

from backbone_data import FRONT
from pack_labels import atomic_json
from qdrive_prefix_loader import QDriveFeatureStore
from vlm_extract import file_digest


def build(features,output):
    store=QDriveFeatureStore(features)
    if store.split!='TRAIN' or len(store)!=85813:
        raise ValueError('The clean full-training input expects all 85,813 TRAIN rows only')
    original=FRONT/'TRAIN'
    tokens=np.load(original/'tokens.npy',allow_pickle=False)
    if len(tokens)!=len(store) or set(tokens)!=set(store.tokens):
        raise ValueError('Qwen and original corpus do not share the exact TRAIN roster')
    output.mkdir(exist_ok=True,parents=True)
    if (output/'complete.json').exists():
        raise FileExistsError(output/'complete.json')
    old_aux=np.load(original/'aux.npy',mmap_mode='r',allow_pickle=False)
    old_logs=np.load(original/'logs.npy',mmap_mode='r',allow_pickle=False)
    old_labels=np.load(original/'labels.npy',mmap_mode='r',allow_pickle=False)
    temp=output/'prefix.pending.npy'
    target=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float16,shape=(len(tokens),67,2560))
    positions={token:i for i,token in enumerate(tokens)}
    by_shard={}
    for row in store.rows:
        by_shard.setdefault(row['shard'],[]).append(row)
    for shard,rows in by_shard.items():
        src=np.array([r['offset'] for r in rows],dtype=np.int64)
        dest=np.array([positions[r['token']] for r in rows],dtype=np.int64)
        origin=features/shard
        if (not np.array_equal([r['log_id'] for r in rows],old_logs[dest])
            or not np.array_equal(np.load(origin/'aux.npy')[src],old_aux[dest])
            or not np.array_equal(np.load(origin/'labels.npy')[src],old_labels[dest])):
            raise ValueError(f'Qwen full TRAIN shared data differs in {shard}')
        values=np.load(origin/'prefix.npy')[src]
        if values.shape!=(len(rows),67,2560) or not np.isfinite(values).all():
            raise ValueError(f'Invalid full TRAIN Qwen prefix in {shard}')
        target[dest]=values
    target.flush()
    del target
    temp.replace(output/'prefix.npy')
    for key in ('tokens','logs','aux','labels'):
        path=output/f'{key}.npy'
        source=(original/f'{key}.npy').resolve(strict=True)
        if path.exists():
            if not path.is_symlink() or path.resolve()!=source:
                raise FileExistsError(path)
        else:
            path.symlink_to(source)
    atomic_json(output/'complete.json',{'status':'PASS','split':'TRAIN','count':len(tokens),'width':2560,
        'source_index_sha256':file_digest(features/'INDEX.json'),'features':str(features.resolve())})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    build(a.features.resolve(),a.output.resolve())
