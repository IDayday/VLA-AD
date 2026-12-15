"""Dispatch one of the controlled input experiments and check the DSW reference."""
from concurrent.futures import ThreadPoolExecutor,wait
from pathlib import Path
import os,sys,subprocess
import numpy as np
from cohorts import TASK

sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
from contract import read,write
sys.path.insert(0,str(TASK.parents[1]/'compute-pool'))
from poollib.monitor import progress
action,phase,stage,model=sys.argv[1:]
root=TASK/'work'/phase
variant={'interpolation':'flow','frequency':'dense','navigation':'cfg'}[phase]
dest=root/stage/model
dest.mkdir(parents=True,exist_ok=True)
cases=read(root/(stage+'.json'))
seeds=['20261121','20261122','20261123'] if stage=='holdout' or phase=='frequency' else ['20261121']
if action=='score':
    def score(v):
        with (dest/f'score{v}.log').open('a') as log:
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                     MPLCONFIGDIR=str(dest/'cache/mpl'),NUMBA_CACHE_DIR=str(dest/'cache'/str(v)))
            subprocess.run([sys.executable,'-B',TASK/'code/probe_score.py',phase,stage,model,str(v),variant],
                           env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(score,[1,2]))
    write(dest/'ACCEPTED.json',dict(status='accepted',phase=phase,stage=stage,model=model,scenes=len(cases),seeds=seeds))
else:
    devs=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(set(devs))==len(devs)==16
    affinity=sorted(os.sched_getaffinity(0))
    def worker(rank):
        with (dest/f'rank{rank:02}.log').open('a') as log:
            subprocess.run(['taskset','-c',','.join(map(str,affinity[rank::16])),'bash',TASK/'code/probe.sh',
                phase,stage,model,str(rank),'16',*seeds],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devs[rank]),
                stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(16) as pool:
        futures=[pool.submit(worker,r) for r in range(16)]
        while True:
            done,pending=wait(futures,timeout=15)
            progress(len(list((dest/variant).glob('*.json'))),len(cases),variant)
            if not pending:
                for f in done: f.result()
                break
    results=[read(dest/variant/(c['token']+'.json')) for c in cases]
    if len({r['device'] for r in results})!=16 or any(r['seeds']!=list(map(int,seeds)) for r in results):
        raise ValueError('Incomplete devices or seeds')
    if stage=='dev':
        for c in read(root/'smoke.json'):
            p=variant+'/'+c['token']+'.json'
            ref=np.asarray(read(root/'smoke'/model/p)['plans'][0])
            current=np.asarray(read(dest/p)['plans'][0]);diff=current-ref
            if np.linalg.norm(diff[:,:2],axis=1).max()>.02 or abs((diff[:,2]+np.pi)%(2*np.pi)-np.pi).max()>.002:
                raise ValueError('DLC vs DSW discrepancy')
    write(dest/'INFERRED.json',dict(status='inferred',devices=16,scenes=len(cases)))
