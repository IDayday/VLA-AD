"""Generate a frozen wide-camera raw plan per token and fixed seed for a TUNE partition."""
import argparse
from concurrent.futures import ThreadPoolExecutor,wait
import os
from pathlib import Path
import subprocess
import sys
from checkpoint import TASK,read,save,checked,digest,verify
BASE='v000-wide'
SEEDS=[20261121,20261122,20261123]
def main(stage,part):
    verify(BASE)
    spec=TASK/'records/round2-cohorts'/stage
    m=spec/f'part-{part:02}.json';cat=read(spec/'MANIFEST.json');assert cat['split']=='TUNE' and cat['parts'][m.name]==digest(m)
    rows=read(m);root=TASK/'work/wide-source'/stage/m.stem;root.mkdir(parents=True,exist_ok=True)
    cpus=sorted(os.sched_getaffinity(0));devs=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(set(devs))==len(devs)==16
    def run(i):
        with (root/f'rank-{i:02}.log').open('a') as log:
            subprocess.run(['taskset','-c',','.join(map(str,cpus[i::16])),sys.executable,'-B',TASK/'code/checkpoint.py','run',BASE,m,root/'predictions',
                '--rank',str(i),'--ranks','16','--seeds',*map(str,SEEDS)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devs[i]),stdout=log,stderr=subprocess.STDOUT,check=True)
    sys.path.insert(0,str(TASK.parents[1]/'compute-pool'))
    from poollib.monitor import progress
    with ThreadPoolExecutor(16) as pool:
        jobs=[pool.submit(run,i) for i in range(16)]
        while not all(f.done() for f in jobs):
            wait(jobs,timeout=15);progress(len(list((root/'predictions').glob('*.json'))),len(rows),'raw_wide_single')
        for f in jobs:f.result()
    devices=set();sha=digest(checked(BASE)/'CHECKPOINT.json');mid=digest(m)
    for r in rows:
        z=read(root/'predictions'/(r['token']+'.json'));assert z['token']==r['token'] and z['archive']==sha and z['manifest']==mid
        assert z['seeds']==SEEDS and z['candidate_count']==1;devices.add(z['device'])
    assert len(devices)==16
    save(root/'ACCEPTED.json',dict(status='accepted',archive=sha,manifest=mid,observations=len(rows),seeds=SEEDS,devices=sorted(devices)))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
