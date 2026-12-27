"""Keep this allocation's R34 dispatcher alive, without touching other jobs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from engine34 import root,put


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--worker',required=True)
    a=p.parse_args()
    here=Path(__file__).resolve().parent
    folder=root()/'private'/'nodes'/a.worker
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'node.lock').open('a') as lock, (root()/'private/primary-allocation.lock').open('a') as primary:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            fcntl.flock(primary,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('R34 primary allocation already owned; no duplicate dispatcher',flush=True)
            return
        put(root()/'private/primary-owner.json',dict(worker=a.worker,pid=os.getpid(),
            host=os.environ.get('HOSTNAME',''),state='running'))
        visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
        if visible and visible not in ('all','void'):
            devices=visible.split(',')
        else:
            import torch
            devices=[str(i) for i in range(torch.cuda.device_count())]
        devices=devices[:int(os.environ.get('R34_ALLOCATED_DEVICES','16'))]
        if len(devices)<16:
            raise RuntimeError('R34 allocation has fewer than its requested sixteen devices')
        command=['bash','run.sh','queue','--worker',a.worker,'--shards','8',
                 '--train-slots',','.join(devices[:4])+';'+','.join(devices[4:8]),
                 '--devices',','.join(devices[8:16]),
                 '--workers','4','--cpu','2','--follow']
        while True:
            with (folder/'dispatcher.log').open('ab') as log:
                proc=subprocess.Popen(command,cwd=here,stdout=log,stderr=log)
                rc=proc.wait()
            status=root()/'public'/'status'/(a.worker+'.json')
            try:
                state=json.loads(status.read_text())
                if rc==0 and not any(state[k] for k in ('pending','running_here','failed_here')):
                    put(root()/'private/primary-owner.json',dict(worker=a.worker,state='completed'))
                    return
            except (OSError,ValueError,KeyError):
                pass
            time.sleep(60)


if __name__=='__main__':
    main()
