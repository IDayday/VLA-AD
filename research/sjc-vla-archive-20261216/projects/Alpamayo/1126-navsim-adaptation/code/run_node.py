"""Launch one rank per assigned PPU, verify against DSW, then score both versions."""
from concurrent.futures import ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

TASK=Path(__file__).resolve().parents[1]
CODE=TASK/'code'
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
from contract import read,write
def main():
    stage,model,*variants=sys.argv[1:]
    devs=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devs))!=16 or len(devs)!=16:
        raise RuntimeError('Expected all 16 assigned PPUs')
    root=TASK/'work'/stage/model
    root.mkdir(parents=True,exist_ok=True)
    manifest=TASK/'work'/f'{stage}.json'
    smoke=read(TASK/'work/smoke.json')
    ids=sorted(os.sched_getaffinity(0))
    def worker(rank):
        aff=','.join(map(str,ids[rank::16]))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=devs[rank])
        with (root/f'rank-{rank:02}.log').open('a') as log:
            subprocess.run(['taskset','-c',aff,'bash',CODE/'predict.sh',manifest,model,*variants,
                          '--rank',str(rank),'--ranks','16','--stage',stage,'--seeds',
                          *(['20261121','20261122','20261123'] if stage=='holdout' else ['20261121'])],
                          cwd=TASK,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    sys.path.insert(0,str(TASK.parents[1]/'compute-pool'))
    from poollib.monitor import progress
    total=len(read(manifest))*len(variants)
    with ThreadPoolExecutor(16) as pool:
        futures=[pool.submit(worker,r) for r in range(16)]
        while True:
            done,pending=wait(futures,timeout=12)
            actual=sum(len(list((root/v).glob('*.json'))) for v in variants)
            progress(actual,total,'paired_inference')
            if not pending:
                for f in done:
                    f.result()
                break
    for variant in variants:
        records=[read(root/variant/(c['token']+'.json')) for c in read(manifest)]
        if len({r['device'] for r in records})!=16:
            raise ValueError('Missing physical device coverage')
        if stage=='dev':
            for c in smoke:
                tok=c['token']
                a=np.array(read(TASK/'work/smoke'/model/variant/(tok+'.json'))['plans'])
                b=np.array(read(root/variant/(tok+'.json'))['plans'])
                if np.linalg.norm((a-b)[:,:,:2],axis=-1).max()>.02 or np.abs((a[:,:,2]-b[:,:,2]+np.pi)%(2*np.pi)-np.pi).max()>.002:
                    raise ValueError('DSW versus DLC trajectory mismatch '+tok)
    write(root/'INFERRED.json',dict(status='inferred',stage=stage,model=model,variants=variants,ranks=16))
if __name__=='__main__':
    main()
