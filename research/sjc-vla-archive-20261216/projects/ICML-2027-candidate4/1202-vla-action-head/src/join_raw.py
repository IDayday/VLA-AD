"""Align raw, unprojected VLM features to a validated corpus without reading any outcomes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import uuid
import numpy as np
from scene_keys import block_keys, verify_cached_keys


def load(p):return np.load(p,mmap_mode='r',allow_pickle=False)

def merge(raw,previous,out,split):
    source=raw/split;ref=previous/split;target=out/split
    plan=json.loads((source/'plan.json').read_text());meta=json.loads((ref/'complete.json').read_text());n=meta['rows']
    if target.exists():raise FileExistsError(target)
    out.mkdir(exist_ok=True,parents=True);tmp=target.with_name('.'+split+'-'+uuid.uuid4().hex);tmp.mkdir()
    ids=load(ref/'index.npy');stored_keys=load(ref/'token.npy');row_for={int(idx):j for j,idx in enumerate(ids)};found=np.zeros(n,bool)
    if len(row_for)!=n or len(stored_keys)!=n:raise ValueError('Duplicate or missing reference observation')
    full_keys=[None]*n
    z=np.lib.format.open_memmap(tmp/'z.npy',mode='w+',dtype='uint16',shape=(n,64,1536));m=np.lib.format.open_memmap(tmp/'mask.npy',mode='w+',dtype=bool,shape=(n,64));aux=load(ref/'aux.npy')
    for ch in plan['chunks']:
        folder=source/ch['name'];mark=folder/'complete.json'
        if not mark.exists():continue
        proof=json.loads(mark.read_text());
        if proof['plan_sha256']!=ch['sha256'] or proof['width']!=1536:raise ValueError(f'Invalid raw block {folder}')
        indexes,original_keys=block_keys(folder,ch);wanted=[(i,row_for[int(v)]) for i,v in enumerate(indexes) if int(v) in row_for]
        if not wanted:continue
        src,dest=np.array(wanted).T
        if found[dest].any() or not np.array_equal(aux[dest],load(folder/'aux.npy')[src]):raise ValueError('Feature alignment changed')
        for k,value in zip(dest,original_keys[src],strict=True):full_keys[k]=value
        z[dest]=load(folder/'z.npy')[src];m[dest]=load(folder/'mask.npy')[src];found[dest]=True
    if not found.all():raise ValueError(f'Missing {int((~found).sum())} raw scenes')
    keys=np.asarray(full_keys,dtype=str);verify_cached_keys(stored_keys,keys)
    if len(set(keys))!=n:raise ValueError('Duplicated official identities')
    np.save(tmp/'token.npy',keys,allow_pickle=False);z.flush();m.flush()
    for arr in ref.glob('*.npy'):
        if arr.name not in ('z.npy','mask.npy','token.npy'):os.link(arr,tmp/arr.name)
    meta.update(width=1536,source=str(source.resolve()),shared_metadata_from=str(ref.resolve()),original_action_head_weights_used=False,plan_sha256=hashlib.sha256((source/'plan.json').read_bytes()).hexdigest(),token_sha256=hashlib.sha256('\n'.join(keys).encode()).hexdigest())
    (tmp/'complete.json').write_text(json.dumps(meta,indent=2)+'\n');tmp.rename(target);print(split,n,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,default=Path('runtime/raw_vlm_causal_v1'));p.add_argument('--previous',type=Path,default=Path('runtime/corpus-full'));p.add_argument('--out',type=Path,default=Path('runtime/corpus-raw'));p.add_argument('--split',nargs='+',default=['TRAIN','TUNE','TEST','NAVHARD']);args=p.parse_args()
    for split_name in args.split:merge(args.raw,args.previous,args.out,split_name)
