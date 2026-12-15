from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys

TASK=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
from contract import read,write
stage,model,*variants=sys.argv[1:]
root=TASK/'work'/stage/model
receipt=read(root/'INFERRED.json')
assert receipt['variants']==variants and receipt['stage']==stage and receipt['model']==model

def evaluate(version):
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
             NUMBA_CACHE_DIR=str(root/'cache'/str(version)),MPLCONFIGDIR=str(root/'cache/mpl'))
    with (root/f'score-v{version}.log').open('a') as log:
        subprocess.run([sys.executable,'-B',TASK/'code/evaluate.py',stage,model,str(version),*variants],
                       cwd=TASK,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
with ThreadPoolExecutor(2) as pool:
    list(pool.map(evaluate,[1,2]))
write(root/'ACCEPTED.json',dict(receipt,status='accepted',versions=[1,2]))
