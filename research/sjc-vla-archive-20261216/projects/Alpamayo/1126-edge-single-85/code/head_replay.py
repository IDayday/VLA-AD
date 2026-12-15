"""Re-score a single archived Edge output after the frozen head. No candidate search."""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
from checkpoint import TASK,checked,verify,read,save,digest
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
from contract import WORK,retry
from score import runtime,score_case,scoring

VERSION='v007-wide-residual'
HEAD=checked(VERSION)
OLD=TASK.parent/'1126-navsim-adaptation'
OUT=TASK/'records'/VERSION/'transfer'
def original_paths(tokens):
    paths={}
    for p in sorted((WORK/'formal').glob('*-edge-single-tune-*/plan.json')):
        m=read(p)
        for i,c in enumerate(m['cases']):
            if c['token'] in tokens:paths[c['token']]=p.parent/f"rank-{i%m['ranks']:02}"/'predictions'/f"{i//m['ranks']:06}.json"
    if paths.keys()!=tokens:raise ValueError('Unmatched original prediction')
    return paths

def prepare():
    verify(VERSION);sys.path.insert(0,str(HEAD/'policy'))
    from calibrate import ResidualHead
    head=ResidualHead(HEAD/'policy/head.npz')
    mapping={}
    for view,manifest in [('wide',OLD/'work/dev.json'),('original',HEAD/'manifests/dev96.json')]:
        cases=read(manifest);folder=OUT/view;folder.mkdir(parents=True,exist_ok=True)
        save(folder/'cases.json',cases)
        paths=({c['token']:OLD/'work/dev/edge-single/wide'/(c['token']+'.json') for c in cases}
               if view=='wide' else original_paths({c['token'] for c in cases}))
        last_path=None
        parity=[]
        for c in cases:
            if last_path!=c['raw_path']:
                frames=pickle.loads(retry(Path(c['raw_path']).read_bytes));last_path=c['raw_path']
            t=c['token'];idx=c['frame_index'];history=frames[idx-3:idx+1]
            assert history[-1]['token']==t
            r=read(paths[t])
            assert r['token']==t and r['model']=='edge-single' and r['candidate_count']==1
            # Select the predeclared seed before scoring any trajectory.
            j=r['seeds'].index(20261121)
            plan=head(history,np.asarray(r['plans'][j],dtype=np.float64))
            assert plan.shape==(8,3) and np.isfinite(plan).all()
            save(folder/(t+'.json'),dict(token=t,model='edge-single',candidate_count=1,seeds=[20261121],
                  plans=[plan.tolist()],base_sensor=view,source_prediction=str(paths[t]),fit_sha=digest(HEAD/'policy/head.npz')))
            smoke=TASK/'work/smoke'/VERSION/(t+'.json')
            if view=='wide' and smoke.exists():
                ref=read(smoke)
                parity.append(float(np.max(np.abs(plan-np.asarray(ref['plans'][0])))))
        if view=='wide' and (len(parity)!=4 or max(parity)>1e-6):
            raise ValueError(f'End-to-end versus replay inconsistent: {parity}')
        mapping[view]=dict(rows=len(cases),endpoints=sum(c['endpoint'] for c in cases),smoke_errors=parity,manifest=digest(manifest))
    save(OUT/'prepared.json',mapping)

def evaluate(v):
    runtime(v)
    from aggregate import official_v2
    os.environ['NAVSIM_EXP_ROOT']=str(TASK/'work/cache')
    settings=scoring(v)
    for view in ('wide','original'):
        d=OUT/view;cases=read(d/'cases.json')
        ends=[c['token'] for c in cases if c['endpoint']]
        original=pd.read_csv(WORK/'summary'/f'v{v}'/'edge-single/TUNE-20261121.csv',dtype={'token':str}).set_index('token').loc[ends]
        if view=='wide':
            baseline=pd.read_csv(OLD/'work/dev/edge-single'/f'wide-v{v}.csv',dtype={'token':str}).set_index('token').loc[ends,'new']
        else:baseline=original.score
        raw=pd.DataFrame([r for c in cases for r in score_case(v,c,read(d/(c['token']+'.json')),settings)])
        final=(official_v2(raw)[0] if v==2 else raw).set_index('token').loc[ends]
        if v==2 and not np.array_equal(original.two_frame_extended_comfort.notna(),final.two_frame_extended_comfort.notna()):
            raise ValueError('EC coverage mismatch')
        both=pd.DataFrame(dict(old=baseline,new=final.score))
        both.to_csv(d/f'v{v}.csv')
        delta=(both.new-both.old).to_numpy()*100
        boots=np.random.default_rng(31).choice(delta,(10000,len(ends)),replace=True).mean(axis=1)
        save(d/f'v{v}.json',dict(endpoints=len(ends),old=float(baseline.mean()*100),new=float(final.score.mean()*100),
             delta=float(delta.mean()),log_ci=np.quantile(boots,[.025,.975]).tolist(),seed=20261121))
if __name__=='__main__':
    if len(sys.argv)==2:
        evaluate(int(sys.argv[1]));sys.exit()
    prepare()
    from concurrent.futures import ThreadPoolExecutor
    def run(v):
        cache=TASK/'work'/f'cache-replay-{v}';cache.mkdir(exist_ok=True)
        env=dict(os.environ,NUMBA_CACHE_DIR=str(cache/'numba'),MPLCONFIGDIR=str(cache/'mpl'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        with (OUT/f'score{v}.log').open('a') as log:
            subprocess.run([sys.executable,'-B',__file__,str(v)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(run,(1,2)))
    save(OUT/'ACCEPTED.json',dict(status='accepted',archive=digest(HEAD/'CHECKPOINT.json'),protocol='first fixed seed, one archived trajectory, official EC',
         results={view:{str(v):read(OUT/view/f'v{v}.json') for v in (1,2)} for view in ('original','wide')}))
