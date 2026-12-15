"""Generate one direct SDK trajectory per seed, then score that output with the official evaluators."""
from concurrent.futures import ThreadPoolExecutor,wait
import os
from pathlib import Path
import pickle
import subprocess
import sys
import numpy as np
import pandas as pd
from checkpoint import TASK,checked,digest,read,save,verify
from native_cohorts import REC,NAMES,SEEDS
CODE=TASK.parent/'1121-first-baselines/code/navsim_r2'
def paths(name,stage,part):
    assert name in NAMES and stage in ('native384','nativefull')
    study=REC/'cohorts'/stage;root=TASK/'work'/stage/name/f'part-{part:02}'
    m=study/f'part-{part:02}.json';catalog=read(study/'MANIFEST.json');assert digest(m)==catalog['parts'][m.name]
    return study,root,m
def infer(name,stage,part):
    study,root,m=paths(name,stage,part);root.mkdir(parents=True,exist_ok=True)
    loc=study/f'loc-{part:02}.json';input_hash=digest(loc)
    rows=read(loc);assert rows==[{k:c[k] for k in ('token','raw_path','sensor_root','frame_index')} for c in read(m)]
    devs=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(set(devs))==len(devs)==16
    cpus=sorted(os.sched_getaffinity(0));preds=root/'predictions'
    def run(i):
        with (root/f'infer-{i:02}.log').open('a') as log:
            subprocess.run(['taskset','-c',','.join(map(str,cpus[i::16])),sys.executable,'-B',TASK/'code/checkpoint.py','run',name,loc,preds,
                '--rank',str(i),'--ranks','16','--seeds',*map(str,SEEDS)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devs[i]),check=True,stdout=log,stderr=subprocess.STDOUT)
    sys.path.insert(0,str(TASK.parents[1]/'compute-pool'));from poollib.monitor import progress
    with ThreadPoolExecutor(16) as ex:
        jobs=[ex.submit(run,i) for i in range(16)]
        while not all(f.done() for f in jobs):
            wait(jobs,timeout=15);progress(len(list(preds.glob('*.json'))),len(rows),'from camera to native Edge trajectory')
        for f in jobs:f.result()
    devices=set();archive=digest(checked(name)/'CHECKPOINT.json')
    for c in rows:
        z=read(preds/(c['token']+'.json'))
        assert z['token']==c['token'] and z['seeds']==SEEDS and z['archive']==archive and z['manifest']==input_hash and z['candidate_count']==1
        arr=np.asarray(z['plans']);assert arr.shape==(3,8,3) and np.isfinite(arr).all();devices.add(z['device'])
    assert len(devices)==16
    save(root/'INFERRED.json',dict(status='accepted',name=name,observations=len(rows),devices=sorted(devices),archive=archive,manifest=input_hash,seeds=SEEDS,candidate_count=1))
def score(name,stage,part):
    _,root,m=paths(name,stage,part);rr=read(root/'INFERRED.json');assert rr['observations']==len(read(m))
    cores=sorted(os.sched_getaffinity(0));ranks=min(8,len(cores))
    for protocol in (1,2):
        def run(rank):
            cache=root/f'cache-{protocol}-{rank}';cache.mkdir(exist_ok=True)
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(cache/'mpl'),NUMBA_CACHE_DIR=str(cache/'numba'))
            with (root/f'score-{protocol}-{rank}.log').open('a') as log:
                subprocess.run(['taskset','-c',','.join(map(str,cores[rank::ranks])),sys.executable,'-B',__file__,'worker',name,stage,str(part),str(protocol),str(rank),str(ranks)],
                               env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(ranks) as ex:list(ex.map(run,range(ranks)))
    save(root/'SCORED.json',dict(status='accepted',archive=rr['archive'],ranks=ranks,observations=rr['observations']))
def worker(name,stage,part,v,rank,ranks):
    _,root,m=paths(name,stage,part)
    sys.path.insert(0,str(CODE));from score import runtime,scoring,score_case
    runtime(v);os.environ['NAVSIM_EXP_ROOT']=str(root/'cache');settings=scoring(v)
    batch=[]
    for c in read(m)[rank::ranks]:
        p=read(root/'predictions'/(c['token']+'.json'));batch.extend(score_case(v,c,p,settings))
    out=root/f'v{v}-r{rank:02}.pkl';t=out.with_suffix('.tmp');t.write_bytes(pickle.dumps(pd.DataFrame(batch),protocol=pickle.HIGHEST_PROTOCOL));t.replace(out)
def aggregate(name,stage,v):
    folder=REC/'cohorts'/stage;m=read(folder/'MANIFEST.json');sig=digest(checked(name)/'CHECKPOINT.json')
    sys.path.insert(0,str(CODE));from score import runtime;from contract import WORK,retry
    runtime(v);os.environ['NAVSIM_EXP_ROOT']=str(TASK/'work'/stage/name/'cache')
    from aggregate import official_v2
    rows=[];ends={}
    for fname,h in m['parts'].items():
        f=folder/fname;assert digest(f)==h;part=TASK/'work'/stage/name/f.stem
        receipt=read(part/'SCORED.json');assert receipt['status']=='accepted' and receipt['archive']==sig
        for c in read(f):
            if c['endpoint']:
                assert c['token'] not in ends;ends[c['token']]=c['log_name']
        for rank in range(receipt['ranks']):rows.append(pickle.loads(retry((part/f'v{v}-r{rank:02}.pkl').read_bytes)))
    raw=pd.concat(rows,ignore_index=True)
    assert len(ends)==m['endpoints'] and len(raw)==3*m['observations'] and not raw.duplicated(['seed','token']).any()
    pieces=[]
    for seed in SEEDS:
        group=raw[raw.seed==seed].copy()
        df=(official_v2(group)[0] if v==2 else group).set_index('token').loc[list(ends)].copy()
        ref=pd.read_csv(WORK/'summary'/f'v{v}'/'edge-single'/f"{m['split']}-{seed}.csv",dtype={'token':str}).set_index('token').loc[df.index]
        if v==2:assert np.array_equal(df.two_frame_extended_comfort.notna(),ref.two_frame_extended_comfort.notna())
        df=df[['score','no_at_fault_collisions','drivable_area_compliance','ego_progress','time_to_collision_within_bound']]
        df['log']=pd.Series(ends);df['seed']=seed;df['legacy_original']=ref.score
        assert np.isfinite(df.score).all() and df.log.notna().all()
        pieces.append(df.reset_index())
    joined=pd.concat(pieces,ignore_index=True);assert len(joined)==3*m['endpoints']
    dest=TASK/'records'/name/stage;csv=dest/f'v{v}-paired.csv';tmp=csv.with_suffix('.tmp');joined.to_csv(tmp,index=False);tmp.replace(csv)
    by=joined.groupby('seed').score.mean()*100
    save(dest/f'v{v}.json',dict(status='accepted',name=name,stage=stage,archive=sig,manifest=digest(folder/'MANIFEST.json'),endpoints=m['endpoints'],seeds=SEEDS,by_seed=by.to_dict(),score=float(by.mean()),csv=digest(csv)))
def accept(name,stage):
    dest=TASK/'records'/name/stage;cat=read(REC/'cohorts'/stage/'MANIFEST.json');scores={};seeds={}
    for i in (1,2):
        a=read(dest/f'v{i}.json');assert a['archive']==digest(checked(name)/'CHECKPOINT.json') and a['endpoints']==cat['endpoints'] and a['csv']==digest(dest/f'v{i}-paired.csv')
        scores[i]=a['score'];seeds[i]=a['by_seed']
    save(dest/'ACCEPTED.json',dict(status='accepted',name=name,stage=stage,archive=digest(checked(name)/'CHECKPOINT.json'),scores=scores,by_seed=seeds,seeds=SEEDS,
        endpoints=cat['endpoints'],logs=cat['logs'],sessions=cat['sessions'],rows_per_protocol=cat['endpoints']*3,source='fresh 16-PPU native single-output inference for every token and seed',manifest=digest(REC/'cohorts'/stage/'MANIFEST.json')))
if __name__=='__main__':
    op,name,stage,*args=sys.argv[1:]
    {'infer':infer,'score':score,'worker':worker,'aggregate':aggregate,'accept':accept}[op](name,stage,*map(int,args))
