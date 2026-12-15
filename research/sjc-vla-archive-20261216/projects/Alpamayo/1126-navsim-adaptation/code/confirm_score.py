"""Score the external-input replication against the TUNE archive and check its coverage."""
import os
import sys
from pathlib import Path
import subprocess
from cohorts import TASK
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
from contract import read,write

root=TASK/'work/frequency'
cases=read(root/'confirm.json')
receipt=read(root/'confirm/1.5/INFERRED.json')
assert receipt['scenes']==len(cases) and receipt['devices']==16
# The frozen evaluator uses 'dev' for all TUNE evaluations. Bind this input and output
# explicitly to the independent log set in its own evaluator directory.
view=root/'confirmation-evaluation'/'work'
view.mkdir(parents=True,exist_ok=True)
for target,src in [('dev','confirm'),('dev.json','confirm.json')]:
    if not (view/target).is_symlink():(view/target).symlink_to(root/src)
for v in (1,2):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_CACHE_DIR=str(root/'confirm/cache/numba'),MPLCONFIGDIR=str(root/'confirm/cache/mpl'))
    with (root/f'confirm/score{v}.log').open('a') as log:
        subprocess.run([sys.executable,'-B',TASK/'code/probe_score.py','frequency/confirmation-evaluation',
                        'dev','1.5',str(v),'dense'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
write(root/'confirm/1.5/ACCEPTED.json',dict(status='accepted',endpoints=sum(c['endpoint'] for c in cases),seeds=[20261121,20261122,20261123],versions=[1,2]))
