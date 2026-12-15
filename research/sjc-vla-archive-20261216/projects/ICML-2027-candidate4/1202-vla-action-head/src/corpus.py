"""Join fresh visual features to immutable scene identities and make a trainable snapshot."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np

from features_data import NAVSIM_INDEX, NAVHARD_INDEX, read_json
from matched_data import scene_matches, eligible_actions
from score_pack import PackedDriveSuprim
from scene_keys import block_keys


def digest_strings(values):
    return hashlib.sha256('\n'.join(map(str,values)).encode()).hexdigest()


def write_split(args, split):
    base = args.features / split
    plan = read_json(base/'plan.json'); complete=[]
    for entry in plan['chunks']:
        folder=base/entry['name']; mark=folder/'complete.json'
        if mark.exists():
            doc=read_json(mark)
            if doc['plan_sha256'] != entry['sha256'] or doc['count'] != entry['count']:
                raise ValueError(f'Broken receipt {folder}')
            complete.append((folder,entry))
        elif not args.partial:
            raise ValueError(f'Missing {folder}')
    available=sum(entry['count'] for _,entry in complete)
    if args.limit and args.limit>available: raise ValueError(f'Only {available} rows available')
    if not available: raise ValueError('No feature chunks')
    rng=np.random.default_rng(args.seed)
    locations=[]
    for folder,entry in complete:
        ids,toks=block_keys(folder,entry)
        if len(ids)!=entry['count']:raise ValueError(f'Unexpected row count {folder}')
        locations.extend((int(idx),str(tok),folder,i) for i,(idx,tok) in enumerate(zip(ids,toks)))
    if args.limit and args.limit<len(locations):
        locations=[locations[i] for i in rng.choice(len(locations),args.limit,replace=False)]
    locations.sort()
    idx=np.array([i for i,_,_,_ in locations],dtype=np.int64); token=np.array([t for _,t,_,_ in locations]); n=len(token)
    if len(np.unique(token))!=n or len(np.unique(idx))!=n:raise ValueError('Duplicate scene')
    dest=args.output/split
    if dest.exists():raise FileExistsError(dest)
    args.output.mkdir(parents=True,exist_ok=True);tmp=dest.with_name('.'+dest.name+'.'+uuid.uuid4().hex);tmp.mkdir()
    supervised=split in ('TRAIN','TUNE')
    if plan['dtype']!='bfloat16' and plan['dtype']!='bf16':raise ValueError(f'Need BF16 feature cache (got {plan["dtype"]})')
    arrays={}
    for key,shape,dtype in [('z',(n,64,384),'uint16'),('aux',(n,24),'float32'),('mask',(n,64),'bool')]+([('gt',(n,8,3),'float32')] if supervised else []):
        arrays[key]=np.lib.format.open_memmap(tmp/(key+'.npy'),mode='w+',dtype=dtype,shape=shape)
    groups=defaultdict(list)
    for target,(_,_,folder,offset) in enumerate(locations):groups[folder].append((target,offset))
    for folder,rows in groups.items():
        targets,offsets=np.asarray(rows).T
        for k,out in arrays.items():
            source=np.load(folder/(k+'.npy'),mmap_mode='r');out[targets]=source[offsets]
    for a in arrays.values():a.flush()
    if split=='NAVHARD':
        native=read_json(NAVHARD_INDEX)['cases']
        if not all(native[int(i)]['token']==key for i,key in zip(idx,token,strict=True)):
            raise ValueError('NavHard feature identity differs from the complete source manifest')
    else:
        meta=read_json(NAVSIM_INDEX)['rows'];entries=[meta[i] for i in idx]
        if any(e['token']!=t or e['population']!=split for e,t in zip(entries,token)):raise ValueError('Raw scene membership mismatch')
        sessions=np.asarray([e['session'] for e in entries]);logs=np.asarray([e['log_name'] for e in entries]);frame=np.asarray([e['frame_index'] for e in entries])
        np.save(tmp/'session.npy',sessions);np.save(tmp/'log.npy',logs);np.save(tmp/'frame.npy',frame)
    if supervised:
        bank=PackedDriveSuprim(args.labels)
        label_rows=np.asarray([bank.by_token[t] for t in token],dtype=np.int32)
        if split=='TUNE':label_rows-=bank.split_rows['TRAIN']
        if np.any(label_rows<0) or np.any(label_rows>=bank.split_rows[split]):raise ValueError('Score population mismatch')
        np.save(tmp/'label_row.npy',label_rows)
        matches,distances=scene_matches(arrays['aux'],sessions,8)
        np.save(tmp/'partners.npy',matches);np.save(tmp/'match_distance.npy',distances)
    np.save(tmp/'index.npy',idx);np.save(tmp/'token.npy',token)
    record=dict(split=split,rows=n,available_at_snapshot=available,split_size=plan['full_count'],is_full=n==plan['full_count'],source=str(base.resolve()),seed=args.seed,token_sha256=digest_strings(token),plan_sha256=hashlib.sha256((base/'plan.json').read_bytes()).hexdigest(),native_tokens=64,width=384)
    (tmp/'complete.json').write_text(json.dumps(record,indent=2)+'\n');tmp.rename(dest);print(json.dumps(record),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--features',type=Path,default=Path('runtime/features_v1'));p.add_argument('--labels',type=Path,default=Path('results/drivesuprim-pack'));p.add_argument('--output',type=Path,required=True);p.add_argument('--split',nargs='+',required=True,choices=['TRAIN','TUNE','TEST','NAVHARD']);p.add_argument('--partial',action='store_true');p.add_argument('--limit',type=int);p.add_argument('--seed',type=int,default=270401)
    args=p.parse_args()
    for split in args.split:write_split(args,split)


if __name__=='__main__':main()
