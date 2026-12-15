"""Cache exposure paths by original log, then write only approved nCoC labels."""
from pack_real import pack_log,roots
from common import *
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import pickle
import numpy as np
from geometry import LABEL_TIME
import argparse

CACHE=ROOT/'observations'
def cache(workers):
    CACHE.mkdir(exist_ok=True)
    groups=defaultdict(list)
    for r in lines(ROOT/'real-inputs.jsonl'):groups[r['log']].append(r)
    roots()
    ok=0;errors=[]
    with ThreadPoolExecutor(workers) as pool:
        for i,(hits,bad) in enumerate(pool.map(pack_log,[(CACHE,g,True) for g in groups.values()]),1):
            ok+=len(hits);errors.extend(bad)
            if i%50==0:print('INDEXED',i,len(groups),ok,len(errors),flush=True)
    save_json(REC/'real-camera-checks.json',dict(status='PASS' if not errors else 'PARTIAL',valid=ok,
                logs=len(groups),errors=errors,scope='causal training window with intrinsics and raw paths, before expert filtering'))
    print('INDEXED',ok,len(errors),flush=True)

def write_index(cases,dest):
    dest.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(list)
    for r in cases:groups[r['log']].append(r)
    records=[];omitted=[]
    def dump(path,payload):
        data=pickle.dumps(payload,protocol=5)
        if path.exists():
            if path.read_bytes()!=data:raise ValueError('Changed inputs in frozen release')
        else:
            tmp=path.with_suffix('.tmp')
            tmp.write_bytes(data);tmp.replace(path)
    for log,group in sorted(groups.items()):
        items,bad=pickle.loads((CACHE/(log+'.inputs.pkl')).read_bytes())
        images={};inputs={};labels={}
        name='real3-'+hashlib.sha256(log.encode()).hexdigest()[:20]
        for i,r in enumerate(sorted(group,key=lambda r:r['t0_us'])):
            key=r['sample_id']
            if key not in items:
                omitted.append(key);continue
            views,hist,cmd,start,end,token=items[key]
            if cmd!=r['command'] or token!=r['token'] or r['actors'] or r['stage3_source'] not in ('real','relabel'):
                raise ValueError(key)
            trajectory=np.asarray(r['poses_local'],np.float32)
            if trajectory.shape!=(65,3) or not np.isfinite(trajectory).all() or not np.allclose(r['pose_time_s'],LABEL_TIME):raise ValueError(key)
            if r['stage3_source']=='real' and not np.allclose(trajectory,r['original_poses_local'],atol=.0001):raise ValueError(key)
            # The loader dereferences four adjacent positions per decision.
            # Separate slots prevent nearby examples from overwriting an exposure.
            index=4*i+3
            for j,view in views.items():images[index-3+j]=view
            inputs[index]=(hist,cmd)
            labels[index]=(np.rint(LABEL_TIME*1e6).astype(np.int64),trajectory)
            records.append(dict(sample_id=key,row=[token,name,index],log=log,session=r['session'],t0_us=r['t0_us'],
                category=r['event']['kind'],start_us=start,end_us=end,source=r['stage3_source'],origin=r['origin'],map=r['map']))
        dump(dest/(name+'.inputs.pkl'),('/',images,inputs))
        dump(dest/(name+'.targets.pkl'),labels)
    save_json(dest/'manifest.json',records);save_json(dest/'TRAIN.json',[r['row'] for r in records])
    save_json(dest/'assembly.json',dict(accepted=len(records),missing=omitted,status='PASS' if not omitted else 'PARTIAL'))
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3);p.add_argument('--index',type=Path)
    args=p.parse_args()
    if args.index:write_index(list(lines(args.index)),ROOT/'real-index')
    else:cache(args.workers)
