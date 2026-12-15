"""Replace only the prefix of a complete original corpus, reusing labels and indexing."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from multiview_prefix import REPRESENTATION
from pack_labels import atomic_json
from vlm_prefix import FEATURE_ROWS,HIDDEN_SIZE


def read(path):
    return json.loads(path.read_text())


def build(features,base,output):
    started=perf_counter()
    feature_path=features/'INDEX.json'
    feature=read(feature_path)
    source=read(base/'complete.json')
    identity=feature['identity']
    split=identity['split']
    labels=split in ('TRAIN','TUNE')
    if (feature['status']!='PASS' or identity['representation']!=REPRESENTATION or identity['limit'] is not None
        or source['status']!='PASS' or source['split']!=split or bool(source['labels'])!=labels):
        raise ValueError('Need complete matching original and multiview corpora')
    original_tokens=np.load(base/'tokens.npy',allow_pickle=False)
    ordered=sorted(feature['rows'],key=lambda item:item['token'])
    if not np.array_equal(original_tokens,[row['token'] for row in ordered]):
        raise ValueError('Original and multiview corpus token identities differ')
    logs=np.load(base/'logs.npy',allow_pickle=False)
    if not np.array_equal(logs,[row['log_id'] for row in ordered]):
        raise ValueError('Original and multiview log identities differ')
    output.mkdir(parents=True,exist_ok=True)
    receipt=output/'complete.json'
    source_hash=hashlib.sha256(feature_path.read_bytes()).hexdigest()
    if receipt.exists():
        active=read(receipt)
        if active['source_index_sha256']!=source_hash or active['base_corpus']!=str(base.resolve()):
            raise ValueError('Existing output belongs to another feature representation or base corpus')
        return
    grouped={}
    for slot,row in enumerate(ordered):
        grouped.setdefault(row['shard'],[]).append((row['offset'],slot))
    aux=np.load(base/'aux.npy',mmap_mode='r',allow_pickle=False)
    trajectory=np.load(base/'labels.npy',mmap_mode='r',allow_pickle=False) if labels else None
    temp=output/'prefix.tmp.npy'
    prefix=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float16,
                                     shape=(len(ordered),FEATURE_ROWS,HIDDEN_SIZE))
    for shard,pairs in grouped.items():
        offsets,slots=np.array(pairs).T
        folder=features/shard
        if not np.array_equal(np.load(folder/'aux.npy',allow_pickle=False)[offsets],aux[slots]):
            raise ValueError(f'Changed policy state in {folder}')
        if labels and not np.array_equal(np.load(folder/'labels.npy',allow_pickle=False)[offsets],trajectory[slots]):
            raise ValueError(f'Changed native training label in {folder}')
        visible=np.load(folder/'prefix.npy',allow_pickle=False)[offsets]
        if visible.shape!=(len(offsets),FEATURE_ROWS,HIDDEN_SIZE) or not np.isfinite(visible).all():
            raise ValueError(f'Invalid multiview prefix in {folder}')
        prefix[slots]=visible
    prefix.flush()
    del prefix
    temp.replace(output/'prefix.npy')
    reused=('tokens','logs','aux','labels','metrics','progress') if labels else ('tokens','logs','aux')
    for name in reused:
        destination=output/f'{name}.npy'
        target=(base/f'{name}.npy').resolve(strict=True)
        if destination.exists():
            if not destination.is_symlink() or destination.resolve()!=target:
                raise FileExistsError(destination)
        else:
            destination.symlink_to(target)
    atomic_json(receipt,{'status':'PASS','count':len(ordered),'split':split,'labels':labels,
                        'features':str(features.resolve()),'base_corpus':str(base.resolve()),
                        'source_index_sha256':source_hash,'representation':REPRESENTATION,
                        'dense_source':source.get('dense_source'),'seconds':perf_counter()-started})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('features','base','out'):
        p.add_argument(f'--{key}',type=Path,required=True)
    args=p.parse_args()
    build(args.features,args.base,args.out)
