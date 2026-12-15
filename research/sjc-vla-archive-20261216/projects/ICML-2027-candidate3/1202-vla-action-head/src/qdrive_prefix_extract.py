"""Write and verify resume-safe Qwen-Drive prefix shards without action predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import numpy as np

from qdrive_prefix import FEATURE_ROWS,HIDDEN_SIZE,VERSION,QDrivePrefix,configure_runtime,native_observation
from qdrive_prefix_inputs import BATCH,INTEGRATION,SOURCE_MANIFEST,STAGED,TASK,VENDOR,WEIGHT_SHA256,load
from qdrive_prefix_panels import PANELS,SPECS
from vlm_extract import SPLITS, checked_document, digest, distribute_rows, file_digest, policy_inputs, training_label
from vlm_prefix import observations

FIELDS={
    'prefix':((FEATURE_ROWS,HIDDEN_SIZE),np.float16),
    'aux':((24,),np.float32),'history':((16,3),np.float32),'velocity':((16,2),np.float32),
    'acceleration':((16,2),np.float32),'ego_status':((8,),np.float32),'navigation':((),np.uint8),
    'image_grid_thw':((12,3),np.int16),'prompt_sizes':((2,),np.int32),
}


def bind(args):
    staged=args.manifests/f'{args.split}.json'
    original=SOURCE_MANIFEST/f'{args.split}.json'
    staged_bytes=staged.read_bytes()
    original_bytes=original.read_bytes()
    manifest=json.loads(staged_bytes)
    rows=manifest['rows']
    old=json.loads(original_bytes)['rows']
    if (manifest['split']!=args.split or manifest['original_manifest_sha256']!=digest(original_bytes)
        or [r['token'] for r in rows]!=[r['token'] for r in old]):
        raise ValueError('Qwen prefix manifest no longer matches the original token and label roster')
    staged_hash=digest(staged_bytes)
    panel_hash=None
    if args.panel is not None:
        panel_data=(args.panels/f'{args.panel}.json').read_bytes()
        panel=json.loads(panel_data)
        if (panel['panel']!=args.panel or panel['split']!=args.split or panel['qwen_manifest_sha256']!=staged_hash
            or panel['original_manifest_sha256']!=manifest['original_manifest_sha256']):
            raise ValueError('Frozen panel does not belong to this Qwen and original manifest pair')
        positions={r['token']:i for i,r in enumerate(rows)}
        chosen=[positions[token] for token in panel['tokens']]
        if len(set(chosen))!=len(chosen) or len(chosen)!=SPECS[args.panel][1]:
            raise ValueError('Incorrect frozen panel population')
        rows,old=[rows[i] for i in chosen],[old[i] for i in chosen]
        panel_hash=digest(panel_data)
    return rows,old,staged_hash,manifest['original_manifest_sha256'],panel_hash


def provenance(staged_hash,old_hash,panel_hash,args):
    paths=[*(TASK/'src'/n for n in ('qdrive_prefix.py','qdrive_prefix_inputs.py','qdrive_prefix_extract.py',
                                    'qdrive_prefix_panels.py','vlm_prefix.py','vlm_extract.py')),
           BATCH/'code/nav_input.py',INTEGRATION/'code/policy.py',
           *(VENDOR/'src/qwen_drive'/n for n in ('scene.py','configuration_qwen_drive.py','modeling_qwen_drive.py'))]
    import torch
    return {'version':VERSION,'split':args.split,'panel':args.panel,'panel_sha256':panel_hash,
            'staged_sha256':staged_hash,'original_manifest_sha256':old_hash,
            'weight_sha256':WEIGHT_SHA256,'mode':'native_direct_planning_prefill','torch':str(torch.__version__),
            'dtype':'fp16','width':HIDDEN_SIZE,'feature_rows':FEATURE_ROWS,'world':args.world,
            'chunk_size':args.chunk_size,'limit':args.limit,'labels':args.split in ('TRAIN','TUNE'),
            'components_sha256':{str(p):file_digest(p) for p in paths}}


def item_proof(rank,indices,rows):
    return {'rank':rank,'indices':indices,'tokens':[rows[i]['token'] for i in indices],
            'logs':[rows[i]['log_name'] for i in indices]}


def rank_rows(rows,count,world):
    # Synthetic NAVHARD cases resolve the current frame by token. Keep that
    # absence in the native input, using the immutable order only for scheduling.
    ordering=[dict(row,frame_index=i) if row.get('frame_index') is None else row for i,row in enumerate(rows[:count])]
    return distribute_rows(ordering,count,world)


def publish(output,arrays,commit):
    tmp=Path(tempfile.mkdtemp(prefix=f'.{output.name}-',dir=output.parent))
    try:
        for key,array in arrays.items():
            np.save(tmp/f'{key}.npy',array,allow_pickle=False)
        checked_document(tmp/'SHARD.json',commit)
        try:
            tmp.rename(output)
        except OSError:
            if not output.is_dir() or load(output/'SHARD.json')!=commit:
                raise
    finally:
        if tmp.is_dir():
            shutil.rmtree(tmp)


def extract(args):
    import torch

    if (not 0<=args.rank<args.world or args.chunk_size<1 or (args.limit is not None and args.limit<1)):
        raise ValueError('Invalid sample limit or worker layout')
    args.output.mkdir(parents=True,exist_ok=True)
    configure_runtime(args.output/'runtime'/f'rank-{args.rank:04d}')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    rows,old,staged_hash,old_hash,panel_hash=bind(args)
    identity=provenance(staged_hash,old_hash,panel_hash,args)
    checked_document(args.output/'FEATURES.json',identity)
    assigned=rank_rows(rows,min(len(rows),args.limit or len(rows)),args.world)[args.rank]
    base=args.output/f'rank-{args.rank:04d}'
    base.mkdir(exist_ok=True)
    fields=FIELDS|({'labels':((8,3),np.float32)} if identity['labels'] else {})
    paths=[]
    model=None
    started=perf_counter()
    for offset in range(0,len(assigned),args.chunk_size):
        subset=assigned[offset:offset+args.chunk_size]
        chunk=base/f'chunk-{offset//args.chunk_size:05d}'
        proof=item_proof(args.rank,subset,rows)
        if chunk.is_dir():
            if load(chunk/'SHARD.json')!=proof:
                raise ValueError(f'Unexpected sample identities in {chunk}')
        else:
            if model is None:
                model=QDrivePrefix(args.device)
            arrays={key:np.empty((len(subset),*shape),dtype) for key,(shape,dtype) in fields.items()}
            for j,i in enumerate(subset):
                scene,_=native_observation(rows[i])
                values=model.encode(scene)
                _,states=policy_inputs(old[i])
                _,_,aux=observations(states)
                values.update(aux=aux,prompt_sizes=(values['prompt_tokens'],values['image_tokens']))
                for key in FIELDS:
                    arrays[key][j]=values[key]
                if identity['labels']:
                    arrays['labels'][j]=training_label(old[i])
            if not all(np.isfinite(array).all() for array in arrays.values()):
                raise ValueError(f'Nonfinite prefix or state data in {chunk}')
            publish(chunk,arrays,proof)
        paths.append(str(chunk.relative_to(args.output)))
        print(args.split,args.rank,f'{offset+len(subset)}/{len(assigned)}',f'{perf_counter()-started:.2f}s',flush=True)
    checked_document(base/'RANK.json',{'rank':args.rank,'shards':paths,'rows':len(assigned),'identity':identity})


def verify(args):
    rows,_,staged_hash,old_hash,panel_hash=bind(args)
    identity=load(args.output/'FEATURES.json')
    if (identity['version']!=VERSION or identity['staged_sha256']!=staged_hash or identity['panel']!=args.panel
        or identity['panel_sha256']!=panel_hash
        or identity['original_manifest_sha256']!=old_hash or identity['weight_sha256']!=WEIGHT_SHA256):
        raise ValueError('Incorrect Qwen feature or raw observation provenance')
    if identity['limit'] is not None and not args.allow_partial:
        raise ValueError('A small smoke is not a complete split')
    count=min(len(rows),identity['limit'] or len(rows))
    expected=rank_rows(rows,count,identity['world'])
    fields=FIELDS|({'labels':((8,3),np.float32)} if identity['labels'] else {})
    seen={}
    for rank,indices in enumerate(expected):
        base=args.output/f'rank-{rank:04d}'
        receipt=load(base/'RANK.json')
        if receipt['rank']!=rank or receipt['identity']!=identity or receipt['rows']!=len(indices):
            raise ValueError(f'Invalid rank commit {base}')
        count_rank=0
        for name in receipt['shards']:
            chunk=args.output/name
            subset=indices[count_rank:count_rank+identity['chunk_size']]
            if not subset or load(chunk/'SHARD.json')!=item_proof(rank,subset,rows):
                raise ValueError(f'Unexpected Qwen shard slice {chunk}')
            for key,(shape,dtype) in fields.items():
                array=np.load(chunk/f'{key}.npy',mmap_mode='r',allow_pickle=False)
                if array.shape!=(len(subset),*shape) or array.dtype!=dtype:
                    raise ValueError(f'Invalid array {chunk}/{key}.npy')
            if not identity['labels'] and (chunk/'labels.npy').exists():
                raise ValueError('Held-out splits must contain observations only')
            for offset,i in enumerate(subset):
                if i in seen:
                    raise ValueError('Duplicate verified row')
                seen[i]={'token':rows[i]['token'],'log_id':rows[i]['log_name'],'split':args.split,
                         'index':i,'offset':offset,'shard':name}
            count_rank+=len(subset)
        if count_rank!=len(indices):
            raise ValueError(f'Missing expected rank rows {base}')
    if len(seen)!=count or len({r['token'] for r in seen.values()})!=count:
        raise ValueError('Missing or duplicated scene tokens')
    checked_document(args.output/'INDEX.json',{'status':'PASS','identity':identity,'rows':[seen[i] for i in range(count)]})
    print(f'{args.split}: verified {count} rows',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('extract','verify'):
        s=sub.add_parser(name)
        s.add_argument('--split',choices=SPLITS,required=True)
        s.add_argument('--panel',choices=tuple(SPECS))
        s.add_argument('--panels',default=PANELS,type=Path)
        s.add_argument('--manifests',default=STAGED,type=Path)
        s.add_argument('--output',type=Path,required=True)
        if name=='extract':
            s.add_argument('--world',type=int,default=1)
            s.add_argument('--rank',type=int,default=0)
            s.add_argument('--chunk-size',type=int,default=64)
            s.add_argument('--limit',type=int)
            s.add_argument('--device',default='cuda:0')
        else:
            s.add_argument('--allow-partial',action='store_true')
    a=p.parse_args()
    if a.command=='extract':
        extract(a)
    else:
        verify(a)
