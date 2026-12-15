"""Shared invocation of a frozen policy's inference environment."""
import os
from pathlib import Path
import subprocess
from checkpoint import TASK, checked

EXEC = TASK/'records/native-contract/execution'
WORK = TASK/'work/persistent'
DRIVER = TASK/'code/persistent_infer.py'
def start(version,loc,out,timing,seeds,rank,ranks,device,cores,plain=False):
    policy=checked(version)/'policy'
    cached=TASK/'work/cache'
    env=dict(os.environ,ALPAMAYO_ROOT=str(TASK.parent),PYTHONPATH=str(policy/'runtime'),HF_HUB_OFFLINE='1',
             TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',HF_HUB_CACHE=str(TASK.parent/'public/models/hf/hub'),
             TMPDIR=str(cached),XDG_CACHE_HOME=str(cached),MPLCONFIGDIR=str(cached/'mpl'),CUDA_VISIBLE_DEVICES=str(device))
    timing.parent.mkdir(exist_ok=True,parents=True)
    python=TASK.parent/'public/envs/alpamayo-drivers-ppu22/bin/python'
    cmd=['taskset','-c',','.join(map(str,cores)),python,'-B',DRIVER,version,loc,out,timing,'--seeds',*map(str,seeds),
         '--rank',str(rank),'--ranks',str(ranks)]
    if plain:cmd.append('--plain')
    with timing.with_suffix('.log').open('a') as log:
        return subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
