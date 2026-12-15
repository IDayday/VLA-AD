"""Assemble both backbones in the frozen panel order with identical auxiliary data."""

from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
from time import perf_counter

import numpy as np

from qdrive_prefix import FEATURE_ROWS,HIDDEN_SIZE,VERSION
from qdrive_prefix_inputs import TASK,load
from qdrive_prefix_loader import QDriveFeatureStore
from qdrive_prefix_panels import PANELS,SPECS
from vlm_extract import checked_document,file_digest
from pack_labels import atomic_json


def aligned_subset(base,panel,limit):
    tokens=panel['tokens'][:limit]
    old=np.load(base/'tokens.npy',mmap_mode='r',allow_pickle=False)
    slots=np.searchsorted(old,np.asarray(tokens))
    if np.any(slots>=len(old)) or not np.array_equal(old[slots],tokens):
        raise ValueError('Panel token missing from the original ReCogDrive corpus')
    return tokens,slots


def shared_arrays(base,panel,identity,output,tokens,slots):
    already=output/'SOURCE.json'
    output.mkdir(parents=True,exist_ok=True)
    fields=('aux','logs','labels') if panel['supervision_files_allowed'] else ('aux','logs')
    with (output/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if already.is_file():
            if load(already)!=identity:
                raise ValueError('Existing shared arrays have another original source or panel')
        else:
            for key in (*fields,'tokens'):
                array=np.asarray(tokens) if key=='tokens' else np.load(base/f'{key}.npy',mmap_mode='r',allow_pickle=False)[slots]
                tmp=output/f'.{key}.tmp.npy'
                np.save(tmp,array,allow_pickle=False)
                tmp.replace(output/f'{key}.npy')
            checked_document(already,identity)
    return (*fields,'tokens')


def build(args):
    panel_file=args.panels/f'{args.panel}.json'
    panel=load(panel_file)
    base=args.base if args.base else TASK/'cache/corpus-v1'/panel['split']
    reference=load(base/'complete.json')
    if reference['status']!='PASS' or reference['split']!=panel['split']:
        raise ValueError('Expected the original verified ReCogDrive split')
    if args.limit is not None and not 1<=args.limit<len(panel['tokens']):
        raise ValueError('A fixture limit must be smaller than the complete registered panel')
    tokens,slots=aligned_subset(base,panel,args.limit)
    identity={'panel':args.panel,'panel_sha256':file_digest(panel_file),'count':len(tokens),'limit':args.limit,
              'original':str(base.resolve()),'original_sha256':file_digest(base/'complete.json')}
    common=args.output/'shared'/args.panel
    fields=shared_arrays(base,panel,identity,common,tokens,slots)
    dest=args.output/args.backbone/args.panel
    dest.mkdir(parents=True,exist_ok=True)
    store=None
    model_path=None
    if args.backbone=='qwen':
        model_path=args.features if args.features else TASK/'cache/qdrive_prefix-features'/args.panel
        store=QDriveFeatureStore(model_path,allow_partial=args.limit is not None)
        if (store.identity['panel']!=args.panel or store.identity['panel_sha256']!=identity['panel_sha256']
            or tuple(tokens)!=store.tokens[:len(tokens)]):
            raise ValueError('Qwen and original features do not use the same panel and token order')
    width=HIDDEN_SIZE if store else 1536
    native_index=file_digest(model_path/'INDEX.json') if store else reference['source_index_sha256']
    proof=identity|{'backbone':args.backbone,'width':width,'split':panel['split'],'labels':panel['supervision_files_allowed'],
                    'source_index_sha256':native_index,'features':str(model_path.resolve()) if store else reference['features']}
    receipt=dest/'complete.json'
    if receipt.exists():
        old=load(receipt)
        if any(old[k]!=v for k,v in proof.items()):
            raise ValueError('Existing paired corpus has a different provenance')
        return
    start=perf_counter()
    with (dest/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        temp=dest/'prefix.tmp.npy'
        output=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float16,shape=(len(tokens),FEATURE_ROWS,width))
        if store:
            aux=np.load(common/'aux.npy',mmap_mode='r',allow_pickle=False)
            logs=np.load(common/'logs.npy',mmap_mode='r',allow_pickle=False)
            targets=np.load(common/'labels.npy',mmap_mode='r',allow_pickle=False) if panel['supervision_files_allowed'] else None
            for i,token in enumerate(tokens):
                row=store[i]
                if row['token']!=token or row['log_id']!=logs[i] or not np.array_equal(row['aux'],aux[i]):
                    raise ValueError(f'Qwen differs from original token/log/dynamic state at {token}')
                if targets is not None and not np.array_equal(store.label(i),targets[i]):
                    raise ValueError(f'Qwen supervision differs from original at {token}')
                output[i]=row['prefix']
        else:
            original=np.load(base/'prefix.npy',mmap_mode='r',allow_pickle=False)
            for offset in range(0,len(tokens),256):
                selection=slots[offset:offset+256]
                output[offset:offset+len(selection)]=original[selection]
        output.flush()
        del output
        temp.replace(dest/'prefix.npy')
        for field in fields:
            link=dest/f'{field}.npy'
            target=(common/f'{field}.npy').resolve(strict=True)
            if not link.exists():
                link.symlink_to(target)
            elif not link.is_symlink() or link.resolve()!=target:
                raise FileExistsError(link)
        atomic_json(receipt,proof|{'status':'PASS' if args.limit is None else 'PASS_SMOKE',
                                   'seconds':perf_counter()-start,
                                   'representation':VERSION if store else 'original-recogdrive'})
    print(args.panel,args.backbone,len(tokens),width,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',choices=tuple(SPECS),required=True)
    p.add_argument('--backbone',choices=('qwen','recog'),required=True)
    p.add_argument('--panels',type=Path,default=PANELS)
    p.add_argument('--output',type=Path,default=TASK/'cache/qdrive_prefix-corpus')
    p.add_argument('--features',type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--limit',type=int)
    build(p.parse_args())
