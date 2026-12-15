"""Build paired training/development inputs without evaluating held-out episodes."""

import argparse
from pathlib import Path

import numpy as np

from multiview_corpus import build as full_multiview
from multiview_prefix import REPRESENTATION
from pack_labels import atomic_json
from vlm_extract import file_digest,policy_inputs,read_json
from vlm_loader import VLMFeatureStore

ROOT=Path(__file__).resolve().parents[1]
FRONT=ROOT/'cache/corpus-v1'
MULTI=ROOT/'cache/multiview-corpus'
FEATURES=ROOT/'cache/multiview-features'
DEV=ROOT/'evidence/native/tune-panels/dev.json'
TRAIN_PANEL=ROOT/'cache/clean_bank/TRAIN-20k.json'


def rows_from_original(split,tokens):
    source=FRONT/split
    identities=np.load(source/'tokens.npy',allow_pickle=False)
    chosen=np.asarray(tokens)
    positions=np.searchsorted(identities,chosen)
    if np.any(positions>=len(identities)) or not np.array_equal(identities[positions],chosen):
        raise ValueError('Original feature corpus lacks a named training or development token')
    return positions


def mini_or_dev(split,tokens,output,primary,*,extract=False):
    if split not in ('TRAIN','TUNE'):
        raise ValueError('This packer runs only on development data')
    original=FRONT/split
    ix=rows_from_original(split,tokens)
    output.mkdir(parents=True,exist_ok=True)
    original_arrays={name:np.load(original/f'{name}.npy',mmap_mode='r',allow_pickle=False)[ix]
                     for name in ('aux','labels','logs','metrics')}
    if isinstance(primary,VLMFeatureStore):
        if primary.identity.get('representation')!=REPRESENTATION:
            raise ValueError('Expected verified three-camera features')
        observed=[]
        for i,token in enumerate(tokens):
            row=primary[token]
            if row['log_id']!=original_arrays['logs'][i] or not np.array_equal(row['aux'],original_arrays['aux'][i]):
                raise ValueError(f'Three-camera state mismatch {token}')
            if not np.array_equal(primary.label(token),original_arrays['labels'][i]):
                raise ValueError(f'Three-camera raw target mismatch {token}')
            observed.append(row['prefix'])
        prefix=np.stack(observed)
        signature=file_digest(primary.directory/'INDEX.json')
    elif extract:
        input_manifest=read_json(ROOT/'cache/vlm-manifests'/f'{split}.json')['rows']
        cameras=read_json(ROOT/'cache/multiview-manifests'/f'{split}.json')['images']
        original_index={row['token']:index for index,row in enumerate(input_manifest)}
        prefix=np.stack([primary.encode(cameras[original_index[t]],policy_inputs(input_manifest[original_index[t]])[1])['prefix']
                         for t in tokens])
        signature=REPRESENTATION
    else:
        prefix=np.load(original/'prefix.npy',mmap_mode='r',allow_pickle=False)[ix]
        signature=read_json(original/'complete.json')['source_index_sha256']
    for key,values in dict(original_arrays,tokens=np.asarray(tokens),prefix=prefix).items():
        temp=output/f'.{key}.pending.npy'
        np.save(temp,values,allow_pickle=False)
        temp.replace(output/f'{key}.npy')
    atomic_json(output/'complete.json',{'status':'PASS','count':len(tokens),'split':split,
        'source_index_sha256':signature,'tokens_sha256':file_digest(output/'tokens.npy')})
    print('prepared',output,len(tokens),flush=True)


def smoke(output):
    from multiview_prefix import MultiViewPrefix
    from vlm_prefix import configure_runtime
    import torch

    configure_runtime(output/'runtime')
    torch.set_num_threads(1)
    model=MultiViewPrefix()
    for split,panel in (('TRAIN',TRAIN_PANEL),('TUNE',DEV)):
        tokens=read_json(panel)['tokens'][:4]
        mini_or_dev(split,tokens,output/'front'/split,None)
        mini_or_dev(split,tokens,output/'multi'/split,model,extract=True)


def ready(output):
    full_multiview(FEATURES/'TRAIN',FRONT/'TRAIN',MULTI/'TRAIN')
    counted=read_json(MULTI/'TRAIN/complete.json')
    if counted['count']!=85813 or counted['split']!='TRAIN':
        raise ValueError('Expected all 85,813 three-camera training rows')
    tokens=read_json(DEV)['tokens']
    if len(tokens)!=1577:
        raise ValueError('Unexpected development population')
    mini_or_dev('TUNE',tokens,MULTI/'TUNE-dev',VLMFeatureStore(FEATURES/'TUNE'))
    mini_or_dev('TUNE',tokens,MULTI/'front-TUNE-dev',None)
    final={'status':'PASS','training_rows':85813,'dev_rows':1577,
        'train':str(MULTI/'TRAIN'),'multi_dev':str(MULTI/'TUNE-dev'),'front_dev':str(MULTI/'front-TUNE-dev'),
        'dev_manifest_sha256':file_digest(DEV),
        'inputs':{str(p):file_digest(p) for p in (MULTI/'TRAIN/complete.json',
            MULTI/'TUNE-dev/complete.json',MULTI/'front-TUNE-dev/complete.json')}}
    atomic_json(output,final)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('smoke','prepare'))
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    (smoke if a.mode=='smoke' else ready)(a.out)
