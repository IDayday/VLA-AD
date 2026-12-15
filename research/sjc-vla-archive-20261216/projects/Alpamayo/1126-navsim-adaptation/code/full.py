"""Evaluate the frozen promoted Edge input on complete NAVTEST, preserving official v2 EC."""
import argparse
from concurrent.futures import ThreadPoolExecutor,wait
from pathlib import Path
import os
import pickle
import subprocess
import sys
import time

import numpy as np
from cohorts import TASK,BASE
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
from contract import read,write,retry,SEEDS
sys.path.insert(0,str(TASK.parents[1]/'compute-pool'))
from poollib.monitor import progress
ROOT=TASK/'work/full'
MODEL='edge-single'

def prepare():
    logs={}
    for path in sorted((BASE/'formal').glob('*-edge-single-test-*/plan.json')):
        for case in read(path)['cases']:
            logs.setdefault(case['log_name'],[]).append(case)
    groups=[[] for _ in range(12)]
    for _,cases in sorted(logs.items(),key=lambda kv:(-len(kv[1]),kv[0])):
        min(groups,key=len).extend(sorted(cases,key=lambda r:r['frame_index']))
    assert len({c['token'] for g in groups for c in g})==sum(map(len,groups))==12146
    for shard,group in enumerate(groups):
        write(ROOT/f'part-{shard:02}/cases.json',group)

def worker(kind,variant,shard,rank,ranks,version):
    import pandas as pd
    from score import runtime,scoring,score_case
    src=ROOT/f'part-{shard:02}'
    rows=read(src/'cases.json')[rank::ranks]
    if kind=='gpuworker':
        # Reuse the production entry in independent rank directories.
        target=src/'predictions'/f'rank-{rank:02}'
        remaining=[]
        for c in rows:
            p=target/(c['token']+'.json')
            if not p.exists():remaining.append(c);continue
            r=read(p)
            if (r['model'],r['token'],r['variant'],r['seeds'])!=(MODEL,c['token'],variant,list(SEEDS)):
                raise ValueError('Existing trajectory belongs to another policy')
        if not remaining:return
        plan=src/f'inputs-{rank:02}.json'
        write(plan,remaining)
        os.execv(str(TASK/'run_policy.sh'),[str(TASK/'run_policy.sh'),MODEL,str(plan),str(target),'--policy',variant,'--seeds',*map(str,SEEDS)])
    runtime(version)
    os.environ['NAVSIM_EXP_ROOT']=str(ROOT/'cache')
    settings=scoring(version)
    dataset=[]
    for i,c in enumerate(rows):
        orig=rank+i*ranks
        pred=read(src/'predictions'/f'rank-{orig%16:02}'/(c['token']+'.json'))
        if pred['seeds']!=list(SEEDS) or pred['variant']!=variant:raise ValueError('Seed or variant mismatch')
        dataset.extend(score_case(version,c,pred,settings))
    target=src/f'v{version}-r{rank:02}.pkl'
    temp=target.with_suffix('.tmp')
    temp.write_bytes(pickle.dumps(pd.DataFrame(dataset),protocol=pickle.HIGHEST_PROTOCOL))
    temp.replace(target)

def node(kind,variant,shard):
    src=ROOT/f'part-{shard:02}'
    rows=read(src/'cases.json')
    gpu=kind=='infer'
    ranks=16 if gpu else 8
    versions=[0] if gpu else [1,2]
    cores=sorted(os.sched_getaffinity(0))
    devs=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if gpu and len(set(devs))!=16:raise ValueError('Expected exclusive 16 PPUs')
    for v in versions:
        def launch(rank):
            cache=src/'cache'/f'v{v}-r{rank:02}'
            cache.mkdir(exist_ok=True,parents=True)
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                     MKL_NUM_THREADS='1',MPLCONFIGDIR=str(cache/'mpl'),NUMBA_CACHE_DIR=str(cache/'numba'),TMPDIR=str(cache))
            if gpu:env['CUDA_VISIBLE_DEVICES']=devs[rank]
            cmd=['taskset','-c',','.join(map(str,cores[rank::ranks])),sys.executable,'-B',__file__,
                 'gpuworker' if gpu else 'cpuworker',variant,str(shard),'--rank',str(rank),'--ranks',str(ranks),'--version',str(v)]
            with (src/f'{kind}-v{v}-r{rank:02}.log').open('a') as log:
                subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(ranks) as exe:
            allf=[exe.submit(launch,r) for r in range(ranks)]
            while True:
                done,unfinished=wait(allf,timeout=20)
                n=len(list((src/'predictions').glob('rank-*/*.json'))) if gpu else len(done)
                progress(n,len(rows) if gpu else ranks,kind+str(v))
                if not unfinished:
                    for f in done:f.result()
                    break
    if gpu:
        devices=set()
        for i,c in enumerate(rows):
            r=read(src/'predictions'/f'rank-{i%16:02}'/(c['token']+'.json'))
            if r['seeds']!=list(SEEDS) or r['variant']!=variant or r['token']!=c['token'] or np.shape(r['plans'])!=(3,8,3):raise ValueError('Invalid output')
            devices.add(r['device'])
        if len(devices)!=16:raise ValueError('Missing PPU')
    write(src/('INFERRED.json' if gpu else 'SCORED.json'),dict(status='inferred' if gpu else 'scored',model=MODEL,variant=variant,scenes=len(rows)))

def aggregate(variant,version):
    import pandas as pd
    from score import runtime
    runtime(version)
    from aggregate import official_v2
    frames=[];logs={}
    for src in sorted(ROOT.glob('part-*')):
        receipt=read(src/'SCORED.json')
        assert receipt['variant']==variant and receipt['status']=='scored'
        logs.update({c['token']:c['log_name'] for c in read(src/'cases.json')})
        frames.extend(pickle.loads(retry(p.read_bytes)) for p in sorted(src.glob(f'v{version}-r*.pkl')))
    raw=pd.concat(frames,ignore_index=True)
    assert len(raw)==12146*3 and not raw.duplicated(['seed','token']).any()
    per=[]
    for seed in SEEDS:
        subset=raw.loc[raw.seed==seed].copy()
        final=(official_v2(subset)[0] if version==2 else subset).set_index('token')
        old=pd.read_csv(BASE/'summary'/f'v{version}'/MODEL/f'TEST-{seed}.csv',dtype={'token':str}).set_index('token')
        assert len(final)==len(old)==len(logs)==12146 and set(final.index)==set(old.index)
        if version==2:
            assert final.two_frame_extended_comfort.notna().equals(old.loc[final.index].two_frame_extended_comfort.notna())
        pair=pd.DataFrame(dict(seed=seed,old=old.score,new=final.score))
        for f in ('drivable_area_compliance','no_at_fault_collisions','ego_progress','time_to_collision_within_bound'):
            pair[f+'_old']=old[f];pair[f+'_new']=final[f]
        pair['log']=pair.index.map(logs)
        per.append(pair.reset_index())
    paired=pd.concat(per,ignore_index=True);paired.to_csv(ROOT/f'v{version}-paired.csv',index=False)
    paired['delta']=100*(paired.new-paired.old)
    scene=paired.groupby(['log','token'],as_index=False).delta.mean()
    clusters=scene.groupby(scene.log.str.rsplit('_',n=2).str[0]).delta.agg(['sum','count'])
    ix=np.random.default_rng(26).integers(0,len(clusters),(10000,len(clusters)))
    ci=np.quantile(clusters['sum'].to_numpy()[ix].sum(axis=1)/clusters['count'].to_numpy()[ix].sum(axis=1),[.025,.975])
    write(ROOT/f'v{version}.json',dict(status='accepted',variant=variant,scenes=len(scene),sessions=len(clusters),seeds=list(SEEDS),
          old=float(paired.old.mean()*100),new=float(paired.new.mean()*100),delta=float(paired.delta.mean()),ci=ci.tolist(),
          by_seed=paired.groupby('seed')[['old','new','delta']].mean().to_dict('index')))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind');p.add_argument('variant');p.add_argument('shard',type=int,nargs='?',default=0)
    p.add_argument('--rank',type=int);p.add_argument('--ranks',type=int);p.add_argument('--version',type=int,default=0)
    a=p.parse_args()
    if a.kind=='prepare':prepare()
    elif a.kind=='aggregate':aggregate(a.variant,a.version)
    elif a.kind in ('infer','score'):node(a.kind,a.variant,a.shard)
    else:worker(a.kind,a.variant,a.shard,a.rank,a.ranks,a.version)
