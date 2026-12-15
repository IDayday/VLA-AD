"""Extract the L0/F0/R0 VLM representation in the original corpus format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from multiview_inputs import OUTPUT,ROWS,VIEWS
from multiview_prefix import MultiViewPrefix,REPRESENTATION
from vlm_extract import SPLITS, checked_document, digest, distribute_rows, file_digest, policy_inputs, read_json
from vlm_extract import shard_identity, training_label, verify as verify_shards, write_shard
from vlm_prefix import AUX_SIZE,FEATURE_ROWS,FEATURE_VERSION,HIDDEN_SIZE,WEIGHT_SHA256,WEIGHTS, configure_runtime


def binding(split,manifest_root,views_root):
    old_path=manifest_root/f'{split}.json'
    cameras=views_root/f'{split}.json'
    manifest_data=old_path.read_bytes()
    views_data=cameras.read_bytes()
    manifest=json.loads(manifest_data)
    images=json.loads(views_data)
    if (manifest['split']!=split or images['split']!=split or images['views']!=list(VIEWS) or
        images['reference_manifest_sha256']!=digest(manifest_data) or
        len(images['images'])!=len(manifest['rows'])):
        raise ValueError(f'Camera provenance conflicts with the original {split} manifest')
    return manifest['rows'],images['images'],digest(manifest_data),digest(views_data)


def pipeline_sha(images_hash):
    source=Path(__file__).resolve().parent
    names=('multiview_prefix.py','multiview_extract.py','multiview_inputs.py','vlm_prefix.py','vlm_extract.py')
    return {name:file_digest(source/name) for name in names}|{'view_manifest':images_hash}


def extract(args):
    import torch

    if not 0<=args.rank<args.world or args.chunk_size<1 or (args.limit is not None and args.limit<1):
        raise ValueError('Invalid extraction rank, world, chunk or limit')
    outputs=args.output
    outputs.mkdir(parents=True,exist_ok=True)
    configure_runtime(outputs/'runtime'/f'rank-{args.rank:04d}')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    rows,images,old_hash,image_hash=binding(args.split,args.manifests,args.views)
    pipeline=pipeline_sha(image_hash)
    identity={'version':FEATURE_VERSION,'representation':REPRESENTATION,'split':args.split,
              'manifest_sha256':old_hash,'views_sha256':image_hash,'pipeline_sha256':pipeline,
              'weights':str(WEIGHTS),'weight_sha256':WEIGHT_SHA256,'torch':str(torch.__version__),
              'world':args.world,'chunk_size':args.chunk_size,'limit':args.limit,'views':list(VIEWS)}
    checked_document(outputs/'FEATURES.json',identity)
    assigned=distribute_rows(rows,min(len(rows),args.limit or len(rows)),args.world)[args.rank]
    rank_dir=outputs/f'rank-{args.rank:04d}'
    rank_dir.mkdir(exist_ok=True)
    labels_on=args.split in ('TRAIN','TUNE')
    model=None
    commits=[]
    started=perf_counter()
    for start in range(0,len(assigned),args.chunk_size):
        indices=assigned[start:start+args.chunk_size]
        folder=rank_dir/f'chunk-{start//args.chunk_size:05d}'
        proof=shard_identity(args.split,old_hash,args.world,args.chunk_size,args.rank,rows,indices,labels_on,pipeline)
        if folder.exists():
            if read_json(folder/'SHARD.json')!=proof:
                raise ValueError(f'Existing multiview shard has a different identity: {folder}')
        else:
            if model is None:
                model=MultiViewPrefix(args.device)
            features=np.empty((len(indices),FEATURE_ROWS,HIDDEN_SIZE),np.float16)
            aux=np.empty((len(indices),AUX_SIZE),np.float32)
            labels=np.empty((len(indices),8,3),np.float32) if labels_on else None
            for j,i in enumerate(indices):
                row=rows[i]
                original_front,states=policy_inputs(row)
                if Path(images[i][1])!=Path(original_front):
                    raise ValueError('Frozen front path and view triplet disagree')
                result=model.encode(images[i],states)
                features[j]=result['prefix']
                aux[j]=result['aux']
                if labels_on:
                    labels[j]=training_label(row)
            arrays=(features,aux,labels) if labels_on else (features,aux)
            if not all(np.isfinite(array).all() for array in arrays):
                raise ValueError(f'Nonfinite multiview rows in {folder}')
            write_shard(folder,proof,features,aux,labels)
        commits.append(str(folder.relative_to(outputs)))
        print(f'{args.split} rank={args.rank} {start+len(indices)}/{len(assigned)} elapsed={perf_counter()-started:.2f}s',flush=True)
    checked_document(rank_dir/'RANK.json',{'rank':args.rank,'rows':len(assigned),'shards':commits,'identity':identity})


def verify(args):
    _,_,old_hash,image_hash=binding(args.split,args.manifests,args.views)
    identity=read_json(args.output/'FEATURES.json')
    if (identity.get('representation')!=REPRESENTATION or identity.get('views_sha256')!=image_hash or
        identity.get('manifest_sha256')!=old_hash or identity.get('pipeline_sha256')!=pipeline_sha(image_hash)):
        raise ValueError('Verification requires the same multiview pipeline and camera roster')
    verify_shards(args.output,args.manifests/f'{args.split}.json',allow_partial=args.allow_partial)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='command',required=True)
    for name in ('extract','verify'):
        g=s.add_parser(name)
        g.add_argument('--split',choices=SPLITS,required=True)
        g.add_argument('--manifests',type=Path,default=ROWS)
        g.add_argument('--views',type=Path,default=OUTPUT)
        g.add_argument('--output',type=Path,required=True)
        if name=='extract':
            g.add_argument('--device',default='cuda:0')
            g.add_argument('--rank',type=int,default=0)
            g.add_argument('--world',type=int,default=1)
            g.add_argument('--limit',type=int)
            g.add_argument('--chunk-size',type=int,default=64)
        else:
            g.add_argument('--allow-partial',action='store_true')
    a=p.parse_args()
    if a.command=='extract':
        extract(a)
    else:
        verify(a)
