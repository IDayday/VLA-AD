import os,sys,subprocess
from pathlib import Path
from cohorts import TASK
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
from contract import write
stage,m=sys.argv[1:]
root=TASK/'work/route'/stage/m
for v in (1,2):
    with (root/f'score{v}.log').open('a') as log:
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(root/'cache/mpl'),NUMBA_CACHE_DIR=str(root/'cache/numba'))
        subprocess.run([sys.executable,'-B',TASK/'code/probe_score.py','route',stage,m,str(v),'route'],
                       env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
write(root/'ACCEPTED.json',dict(status='accepted',stage=stage,model=m))
