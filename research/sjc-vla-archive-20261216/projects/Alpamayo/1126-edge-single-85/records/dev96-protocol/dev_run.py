"""Execute a frozen single-policy development run and evaluate saved trajectories."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
from checkpoint import TASK, checked, digest, read, save, verify

def generate(version, cohort, seeds):
    folder=checked(version)
    verify(version)
    manifest=folder/'manifests'/f'{cohort}.json'
    cases=read(manifest)
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=16 or len(set(devices))!=16:
        raise ValueError('Expected 16 physical PPUs')
    cpus=sorted(os.sched_getaffinity(0))
    root=TASK/'work'/cohort/version
    root.mkdir(parents=True,exist_ok=True)
    predictions=root/'predictions'
    def worker(rank):
        mask=','.join(map(str,cpus[rank::16]))
        args=['taskset','-c',mask,sys.executable,'-B',TASK/'code/checkpoint.py','run',version,manifest,predictions,
              '--rank',str(rank),'--ranks','16','--seeds',*map(str,seeds)]
        with (root/f'rank{rank:02}.log').open('a') as log:
            subprocess.run(args,env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[rank]),stdout=log,stderr=subprocess.STDOUT,check=True)
    sys.path.insert(0,str(TASK.parents[1]/'compute-pool'))
    from poollib.monitor import progress
    with ThreadPoolExecutor(16) as pool:
        futures=[pool.submit(worker,r) for r in range(16)]
        while True:
            done,remaining=wait(futures,timeout=15)
            progress(len(list(predictions.glob('*.json'))),len(cases),'single_trajectory')
            if not remaining:
                for f in done:f.result()
                break
    uuids=set(); maximum=0.; matched=0
    expected_sha=digest(folder/'CHECKPOINT.json')
    for c in cases:
        p=read(predictions/(c['token']+'.json'))
        if (p['archive'],p['seeds'],p['candidate_count'],p['token'])!=(expected_sha,seeds,1,c['token']):raise ValueError('Identity mismatch')
        uuids.add(p['device'])
        ref=TASK/'work/smoke'/version/(c['token']+'.json')
        if ref.exists() and 20261121 in seeds:
            error=np.asarray(p['plans'][seeds.index(20261121)])-np.asarray(read(ref)['plans'][0])
            if np.linalg.norm(error[:,:2],axis=1).max()>.02 or abs((error[:,2]+np.pi)%(2*np.pi)-np.pi).max()>.002:
                raise ValueError('DLC and DSW disagree')
            maximum=max(maximum,float(abs(error).max()));matched+=1
    if len(uuids)!=16 or (cohort=='dev96' and matched!=len(read(folder/'manifests/smoke.json'))):raise ValueError('Incomplete gate')
    save(root/'INFERRED.json',dict(status='accepted',id=version,sha256=expected_sha,scenes=len(cases),devices=sorted(uuids),
                                  dsw_matches=matched,max_smoke_error=maximum,node=socket.gethostname(),seeds=seeds))

def evaluate(version,cohort,v):
    import pandas as pd
    folder=checked(version)
    src=TASK/'work'/cohort/version
    rows=read(folder/'manifests'/f'{cohort}.json')
    receipt=read(src/'INFERRED.json')
    if receipt['sha256']!=digest(folder/'CHECKPOINT.json'):raise ValueError('Checkpoint mismatch')
    sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
    from score import runtime, scoring, score_case
    runtime(v)
    os.environ['NAVSIM_EXP_ROOT']=str(TASK/'work/cache')
    from aggregate import official_v2
    settings=scoring(v)
    # Offline official scorer only. Prediction has already finished.
    raw=pd.DataFrame([r for c in rows for r in score_case(v,c,read(src/'predictions'/(c['token']+'.json')),settings)])
    ends=pd.DataFrame([c for c in rows if c['endpoint']]).set_index('token')
    out=TASK/'records'/version/cohort;out.mkdir(parents=True,exist_ok=True)
    groups=[]
    for seed,group in raw.groupby('seed'):
        df=(official_v2(group.copy())[0] if v==2 else group).set_index('token').loc[ends.index]
        if v==2:
            parent=TASK.parent/'1121-first-baselines/work/navsim/summary/v2/edge-single'
            split='TUNE' if cohort.startswith('dev') else 'TRAIN'
            ref=pd.read_csv(parent/f'{split}-{seed}.csv',dtype={'token':str}).set_index('token').loc[ends.index]
            assert np.array_equal(df.two_frame_extended_comfort.notna(),ref.two_frame_extended_comfort.notna())
        df=df[['score','drivable_area_compliance','no_at_fault_collisions','ego_progress','time_to_collision_within_bound']].copy()
        df['log']=ends.log_name;df['seed']=int(seed);groups.append(df.reset_index())
    final=pd.concat(groups)
    assert len(final)==len(ends)*len(receipt['seeds']) and not final.duplicated(['token','seed']).any()
    assert np.isfinite(final.score).all()
    tmp=out/f'.v{v}.csv.tmp'
    final.to_csv(tmp,index=False);tmp.replace(out/f'v{v}.csv')
    save(out/f'v{v}.json',dict(status='accepted',version=version,sha256=receipt['sha256'],population=cohort,
                              endpoints=len(ends),seeds=receipt['seeds'],score=float(100*final.score.mean())))

def score_both(version,cohort):
    src=TASK/'work'/cohort/version
    def score(v):
        cache=src/f'cache-v{v}';cache.mkdir(exist_ok=True)
        with (src/f'score-v{v}.log').open('a') as log:
            subprocess.run([sys.executable,'-B',__file__,'evaluate',version,cohort,'--protocol',str(v)],stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(cache/'mpl'),NUMBA_CACHE_DIR=str(cache/'numba')),check=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(score,[1,2]))
    out=TASK/'records'/version/cohort
    save(out/'ACCEPTED.json',dict(status='accepted',version=version,archive=digest(checked(version)/'CHECKPOINT.json'),
                                 scores={str(v):read(out/f'v{v}.json')['score'] for v in [1,2]}))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['infer','score','evaluate']);p.add_argument('version');p.add_argument('cohort')
    p.add_argument('--seeds',nargs='+',type=int,default=[20261121]);p.add_argument('--protocol',type=int,choices=[1,2])
    a=p.parse_args()
    if a.action=='infer':generate(a.version,a.cohort,a.seeds)
    elif a.action=='score':score_both(a.version,a.cohort)
    else:evaluate(a.version,a.cohort,a.protocol)
