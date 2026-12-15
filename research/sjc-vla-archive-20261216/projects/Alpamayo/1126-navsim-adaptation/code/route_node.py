"""Evaluate only a route-wording change, on the same model, sensors and seeds."""
from pathlib import Path
import subprocess,os,sys
from concurrent.futures import ThreadPoolExecutor,wait

from cohorts import TASK
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
from contract import read,write
import numpy as np
root=TASK/'work/route'
stage,model=sys.argv[1:]
cases=read(root/(stage+'.json'))
dest=root/stage/model
folder=dest/'route'
devs=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
assert len(set(devs))==len(devs)==16
cpus=sorted(os.sched_getaffinity(0))
seeds=['20261121'] if stage=='dev' else ['20261121','20261122','20261123']
def worker(rank):
    rows=cases[rank::16]
    if not rows:
        raise ValueError('Empty rank')
    path=dest/f'rank-{rank}.json'
    write(path,rows)
    with (dest/f'rank{rank:02}.log').open('a') as log:
        subprocess.run(['taskset','-c',','.join(map(str,cpus[rank::16])),TASK/'run_policy.sh',model,path,folder,
                        '--policy','route','--seeds',*seeds],cwd=TASK,env=dict(os.environ,CUDA_VISIBLE_DEVICES=devs[rank]),
                        stdout=log,stderr=subprocess.STDOUT,check=True)
sys.path.insert(0,str(TASK.parents[1]/'compute-pool'))
from poollib.monitor import progress
with ThreadPoolExecutor(16) as exe:
    fut=[exe.submit(worker,i) for i in range(16)]
    while True:
        done,pending=wait(fut,timeout=15)
        progress(len(list(folder.glob('*.json'))),len(cases),'route')
        if not pending:
            for f in done:f.result()
            break
for c in cases:
    actual=read(folder/(c['token']+'.json'))
    assert actual['seeds']==list(map(int,seeds)) and actual['token']==c['token']
assert len({read(folder/(c['token']+'.json'))['device'] for c in cases})==16
if stage=='dev':
    for c in read(root/'smoke.json'):
        fname=c['token']+'.json'
        reference=np.array(read(root/'smoke'/model/'route'/fname)['plans'])
        curr=np.array(read(folder/fname)['plans']);diff=curr-reference
        assert np.linalg.norm(diff[:,:,:2],axis=2).max()<.02 and abs((diff[:,:,2]+np.pi)%(2*np.pi)-np.pi).max()<.002
write(dest/'INFERRED.json',dict(status='inferred',stage=stage,model=model,ranks=16))
