"""Twelve independently assigned devices execute the supplied shared queue.

Restart failed workers without changing a task, panel, seed or sampling budget.
Only fixed task completion flags are used to determine global completion.
"""
import json
import os
from pathlib import Path
import subprocess
import time

from panel36 import root,CHECKPOINTS,PARTS,SHARDS


def complete():
    folder=root()/'public/jobs'
    names=['panel']+[kind+'-'+model+'-'+part+'-'+str(shard)
        for model in CHECKPOINTS for part in PARTS for shard in range(SHARDS)
        for kind in ('sample','export')]
    return all((folder/(name+'.json')).exists() for name in names)


def main():
    here=Path(__file__).resolve().parent
    children={}
    retry_at={}
    # This node is the user-specified exclusive available allocation. Its
    # previous research tasks have completed; only synthetic load was paused.
    devices=os.environ.get('R36_DEVICES','0,1,2,3,4,5,6,7,8,9,10,11').split(',')
    while not complete():
        now=time.monotonic()
        for device,proc in list(children.items()):
            rc=proc.poll()
            if rc is not None:
                del children[device]
                retry_at[device]=now+(60 if rc else 10)
                print('device',device,'exit',rc,flush=True)
        if (root()/'YIELD').exists():
            if not children:
                return 75
        else:
            for device in devices:
                if device in children or now<retry_at.get(device,0):
                    continue
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=device)
                for name in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES'):
                    if name in env:
                        env[name]=device
                with (root()/'logs'/('device-'+device+'.log')).open('ab') as log:
                    children[device]=subprocess.Popen(['bash','run.sh','device','--workers','2'],
                        cwd=here,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                print('device',device,'started',flush=True)
        time.sleep(5)
    for proc in children.values():
        proc.wait()
    print('all 25 R36-0 tasks completed',flush=True)


if __name__=='__main__':
    raise SystemExit(main())
