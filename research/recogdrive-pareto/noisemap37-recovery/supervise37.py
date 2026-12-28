"""Twelve single-device workers use the original shared R37 task queue."""
import os
from pathlib import Path
import subprocess
import time

from recover37 import root


def complete():
    folder=root()/'public/jobs'
    return all((folder/(kind+'-'+model+'-'+part+'-'+str(shard)+'.json')).exists()
        for kind in ('sample','export') for model in ('A10','A20','D0')
        for part in ('cal','rep') for shard in (0,1))


def main():
    here=Path(__file__).resolve().parent
    children={}
    retry_at={}
    devices=os.environ.get('R37_DEVICES','0,1,2,3,4,5,6,7,8,9,10,11').split(',')
    workers=os.environ.get('R37_WORKERS','8')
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
                    children[device]=subprocess.Popen(['bash','run.sh','device','--workers',workers],
                        cwd=here,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                print('device',device,'started',flush=True)
        time.sleep(5)
    for proc in children.values():
        proc.wait()
    print('all 12 sample and 12 export tasks completed',flush=True)


if __name__=='__main__':
    raise SystemExit(main())
