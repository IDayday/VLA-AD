"""Verify fresh 16-PPU end-to-end predictions against the complete frozen test replay."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import subprocess
import numpy as np
from checkpoint import TASK,read,save,verify,checked,digest

def main(name):
    verify(name);sha=digest(checked(name)/'CHECKPOINT.json')
    rec=TASK/'records'/name/'fulltest';freeze=read(rec/'FREEZE.json')
    assert freeze['version']==name and freeze['archive']==sha
    path=rec/'direct32.json';items=read(path);assert len(items)==32 and len({x['log_name'] for x in items})==32
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(set(devices))==len(devices)==16
    root=TASK/'work/fulltest-direct'/name;root.mkdir(parents=True,exist_ok=True);cpus=sorted(os.sched_getaffinity(0))
    def run(i):
        with (root/f'rank-{i:02}.log').open('a') as log:
            subprocess.run(['taskset','-c',','.join(map(str,cpus[i::16])),sys.executable,'-B',TASK/'code/checkpoint.py','run',name,
                path,root/'predictions','--rank',str(i),'--ranks','16','--seeds',*map(str,freeze['seeds'])],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i]),check=True,stdout=log,stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(16) as pool:list(pool.map(run,range(16)))
    physical=set();xy=yaw=0.
    for c in items:
        token=c['token'];fresh=read(root/'predictions'/(token+'.json'))
        old=read(TASK/'work/fulltest'/name/c['score_part']/'predictions'/(token+'.json'))
        assert old['token']==fresh['token']==token and old['archive']==fresh['archive']==sha
        assert fresh['candidate_count']==old['candidate_count']==1 and fresh['seeds']==old['seeds']==freeze['seeds']
        diff=np.asarray(fresh['plans'])-np.asarray(old['plans']);assert diff.shape==(3,8,3) and np.isfinite(diff).all()
        xy=max(xy,float(np.linalg.norm(diff[:,:,:2],axis=-1).max()))
        yaw=max(yaw,float(np.abs(np.arctan2(np.sin(diff[:,:,2]),np.cos(diff[:,:,2]))).max()))
        physical.add(fresh['device'])
    if xy>.02 or yaw>.002 or len(physical)!=16:raise ValueError((xy,yaw,len(physical)))
    save(rec/'direct16.json',dict(status='accepted',archive=sha,manifest=digest(path),seeds=freeze['seeds'],cases=32,devices=sorted(physical),
         max_xy_m=xy,max_yaw_rad=yaw))
if __name__=='__main__':main(sys.argv[1])
