"""Evaluate the same frozen single-trajectory composition using existing first-batch samples."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
from checkpoint import TASK,checked,digest,read,save,verify
VER=os.environ['EDGE85_POLICY']; CP=checked(VER)
if read(CP/'policy/config.json')['geometry']!='original':raise ValueError('Expected original-view archived Edge predictions')
sys.path.insert(0,str(CP/'policy'))
from calibrate import ResidualHead
from visual_head import VisualHead
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
from contract import WORK,SEEDS,retry
from score import runtime,scoring,score_case

def roots(stage):
    return TASK/'records'/VER/stage,TASK/'work'/stage/VER

def score_worker(stage,part,rank,ranks,v):
    rec,root=roots(stage)
    catalog=read(rec/'inputs/MANIFEST.json');p=rec/'inputs'/f'part-{part:02}.json'
    assert digest(p)==catalog['parts'][p.name]
    cases=read(p)[rank::ranks]
    runtime(v);cache=root/'cache';os.environ['NAVSIM_EXP_ROOT']=str(cache)
    settings=scoring(v)
    out=root/f'part-{part:02}';out.mkdir(parents=True,exist_ok=True)
    head=ResidualHead(CP/'policy/head.npz')
    refinement=VisualHead(CP/'policy/visual-head.npz')
    source=TASK/'work/f003-vision'/('test-projected' if stage=='fulltest' else 'development-projected')
    visual_receipt=read(source/'ACCEPTED.json')
    assert visual_receipt['status']=='accepted' and digest(source/'tokens.json')==visual_receipt['tokens']
    position={token:i for i,token in enumerate(read(source/'tokens.json'))}
    image=np.load(source/'array.npy',mmap_mode='r',allow_pickle=False)
    assert len(position)==image.shape[0]==visual_receipt['rows']
    batch=[];last=None
    for c in cases:
        t=c['token'];idx=c['frame_index']
        if last!=c['raw_path']:
            frames=pickle.loads(retry(Path(c['raw_path']).read_bytes));last=c['raw_path']
        history=frames[idx-3:idx+1]
        assert len(history)==4 and history[-1]['token']==t
        original=read(Path(c['prediction']))
        if (original['token'],original['model'],original['candidate_count'],original['seeds'])!=(t,'edge-single',1,list(SEEDS)):
            raise ValueError('Invalid archived prediction')
        predicted=dict(token=t,model='edge-single',candidate_count=1,seeds=list(SEEDS),
                       plans=[refinement.apply(history,head(history,np.array(plan,dtype=np.float64)),image[position[t]]).tolist() for plan in original['plans']])
        if v==1:
            (out/'predictions').mkdir(exist_ok=True)
            save(out/'predictions'/(t+'.json'),dict(predicted,archive=digest(CP/'CHECKPOINT.json'),source=c['prediction']))
        batch.extend(score_case(v,c,predicted,settings))
    target=out/f'v{v}-r{rank:02}.pkl';tmp=target.with_suffix('.tmp')
    tmp.write_bytes(pickle.dumps(pd.DataFrame(batch),protocol=pickle.HIGHEST_PROTOCOL));tmp.replace(target)

def score_partition(stage,part):
    verify(VER)
    rec,root=roots(stage);out=root/f'part-{part:02}';out.mkdir(parents=True,exist_ok=True)
    cpus=sorted(os.sched_getaffinity(0));ranks=min(8,len(cpus))
    for v in (1,2):
        def launch(rank):
            cache=out/f'cache{v}-{rank:02}';cache.mkdir(exist_ok=True)
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(cache/'mpl'),NUMBA_CACHE_DIR=str(cache/'numba'))
            with (out/f'score{v}-{rank:02}.log').open('a') as log:
                subprocess.run(['taskset','-c',','.join(map(str,cpus[rank::ranks])),sys.executable,'-B',__file__,'worker',stage,str(part),
                    '--rank',str(rank),'--ranks',str(ranks),'--version',str(v)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(ranks) as pool:list(pool.map(launch,range(ranks)))
    cases=read(rec/'inputs'/f'part-{part:02}.json');assert len(list((out/'predictions').glob('*.json')))==len(cases)
    save(out/'SCORED.json',dict(status='accepted',ranks=ranks,rows=len(cases),version=VER,archive=digest(CP/'CHECKPOINT.json')))

def aggregate(stage,v):
    rec,root=roots(stage);catalog=read(rec/'inputs/MANIFEST.json');parts=[];allcases=[]
    runtime(v);os.environ['NAVSIM_EXP_ROOT']=str(root/'cache')
    from aggregate import official_v2
    for part,sha in catalog['parts'].items():
        folder=root/Path(part).stem
        receipt=read(folder/'SCORED.json');p=rec/'inputs'/part
        assert receipt['archive']==digest(CP/'CHECKPOINT.json') and digest(p)==sha
        allcases.extend(read(p))
        for r in range(receipt['ranks']):
            parts.append(pickle.loads(retry((folder/f'v{v}-r{r:02}.pkl').read_bytes)))
    raw=pd.concat(parts,ignore_index=True)
    assert len(raw)==3*catalog['observations'] and not raw.duplicated(['token','seed']).any()
    ends={c['token']:c['log_name'] for c in allcases if c['endpoint']};assert len(ends)==catalog['endpoints']
    outputs=[]
    for seed in SEEDS:
        group=raw[raw.seed==seed].copy()
        final=(official_v2(group)[0] if v==2 else group).set_index('token').loc[list(ends)]
        old=pd.read_csv(WORK/'summary'/f'v{v}'/'edge-single'/f"{catalog['split']}-{seed}.csv",dtype={'token':str}).set_index('token').loc[list(ends)]
        assert np.isfinite(final.score).all()
        if v==2:assert np.array_equal(final.two_frame_extended_comfort.notna(),old.two_frame_extended_comfort.notna())
        out=pd.DataFrame(dict(seed=seed,old=old.score,new=final.score,log=pd.Series(ends)))
        for f in ['no_at_fault_collisions','drivable_area_compliance','ego_progress','time_to_collision_within_bound']:
            out[f]=final[f]
        out.index.name='token';outputs.append(out.reset_index())
    joined=pd.concat(outputs,ignore_index=True);assert len(joined)==len(ends)*3 and joined.log.notna().all()
    joined.to_csv(rec/f'v{v}-paired.csv',index=False)
    paired=joined.groupby(['log','token'],as_index=False)[['old','new']].mean()
    paired['delta']=100*(paired.new-paired.old)
    clusters=paired.groupby(paired.log.str.rsplit('_',n=2).str[0]).delta.agg(['sum','count'])
    rng=np.random.default_rng(31);idx=rng.integers(0,len(clusters),(10000,len(clusters)))
    boot=clusters['sum'].to_numpy()[idx].sum(axis=1)/clusters['count'].to_numpy()[idx].sum(axis=1)
    save(rec/f'v{v}.json',dict(status='accepted',version=VER,sha256=digest(CP/'CHECKPOINT.json'),population=stage,
         endpoints=len(ends),sessions=len(clusters),seeds=list(SEEDS),original=float(joined.old.mean()*100),score=float(joined.new.mean()*100),
         delta=float(paired.delta.mean()),session_delta_ci=np.quantile(boot,[.025,.975]).tolist(),per_seed=(joined.groupby('seed').new.mean()*100).to_dict()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','score','aggregate']);p.add_argument('stage');p.add_argument('part',type=int,nargs='?',default=0)
    p.add_argument('--version',type=int,choices=[1,2]);p.add_argument('--rank',type=int);p.add_argument('--ranks',type=int);a=p.parse_args()
    if a.action=='score':score_partition(a.stage,a.part)
    elif a.action=='worker':score_worker(a.stage,a.part,a.rank,a.ranks,a.version)
    else:aggregate(a.stage,a.version)
