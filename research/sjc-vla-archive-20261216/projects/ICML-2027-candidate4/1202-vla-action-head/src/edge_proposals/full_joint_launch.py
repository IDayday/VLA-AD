"""Run the preregistered nine point and four eligible set heads in one 16-card allocation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import torch
from full_fit import BONES, CONTRACT, HERE, OUT, TARGETS, arms, json_file, read, sha, trained


def run(bone):
    host=socket.gethostname(); devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');real=json.loads(os.environ.get('COMPUTE_POOL_DEVICES','[]'))
    assignments={family:arms(bone,family) for family in ('point','sets')}
    if (host!=TARGETS[bone] or os.environ.get('COMPUTE_POOL_NODE')!=host or torch.cuda.device_count()!=16
            or len(set(devices))!=16 or real!=list(range(16))):raise ValueError('Expected one complete assigned node')
    if len(assignments['point'])!=9 or len(assignments['sets'])!=4 or any(m=='set-native' for m,_ in assignments['sets']):
        raise ValueError('Only the admitted 13 teacher-only heads share this allocation')
    work=[(f,m,s) for f,runs in assignments.items() for m,s in runs];completed={f:{} for f in assignments}
    def one(i,method,seed):
        folder=trained(bone,method,seed);folder.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i],OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
        with (folder/'train.log').open('a') as log:
            subprocess.run([sys.executable,'-B',str(HERE/'full_fit.py'),'fit',bone,'--method',method,'--seed',str(seed)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        p=read(folder/'complete.json')
        if p['identity']['rows']!=72075 or p['weights_sha256']!=sha(folder/'weights.pt'):raise ValueError('Changed full-A student')
        return p['weights_sha256']
    out=OUT/'trained'/bone;out.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(len(work)) as pool:
        jobs={pool.submit(one,i,m,s):(f,m,s) for i,(f,m,s) in enumerate(work)}
        for ended in as_completed(jobs):
            family,method,seed=jobs[ended];completed[family][f'{method}-{seed}']=ended.result()
            if len(completed[family])==len(assignments[family]):
                json_file(out/(family+'-complete.json'),{'status':'FULL_WORLD_GRID_FROZEN','bone':bone,'family':family,'weights':completed[family],
                          'contract_sha256':sha(CONTRACT),'devices_used':len(assignments[family])})
            print(family,method,seed,'completed',flush=True)
    json_file(out/'joint-allocation.json',{'allocated_devices':16,'simultaneously_fitted_heads':len(work),'host':host,'families':{f:sha(out/(f+'-complete.json')) for f in assignments}})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('bone',choices=BONES);run(p.parse_args().bone)
