"""Persistent assigned-device workers. Native queue38 owns every scientific job."""
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time

from queue38 import root,jobs,done
from resource38 import Lease,write


def main():
    here=Path(__file__).resolve().parent
    folder=root()/'private'
    children={}
    retry_at={}
    roles={}
    slots={}
    with (folder/'node.lock').open('a') as node,ExitStack() as stack:
        fcntl.flock(node,fcntl.LOCK_EX|fcntl.LOCK_NB)
        devices=os.environ['R38_DEVICES'].split(',')
        for i,device in enumerate(devices):
            path=folder/'devices'/(os.environ.get('HOSTNAME','node')+'-'+device+'.lock')
            path.parent.mkdir(parents=True,exist_ok=True)
            lock=stack.enter_context(path.open('a'))
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            slots[device]=lock
            roles[device]='frozen' if i<2 else 'online'
        lease=Lease()
        def yield_requested(*_):
            (root()/'YIELD').touch()
        signal.signal(signal.SIGTERM,yield_requested)
        signal.signal(signal.SIGINT,yield_requested)
        lease.acquire()
        try:
            wanted=[j for j in jobs() if j.role in ('online','frozen')]
            while not all(done(j.name) for j in wanted):
                now=time.monotonic()
                for device,proc in list(children.items()):
                    rc=proc.poll()
                    if rc is None:
                        continue
                    del children[device]
                    if rc==0:
                        roles[device]='device'
                    retry_at[device]=now+(60 if rc not in (0,75) else 5)
                    print('device',device,'exit',rc,flush=True)
                if (root()/'YIELD').exists():
                    if not children:
                        return 75
                else:
                    for device,lock in slots.items():
                        if device in children or now<retry_at.get(device,0):
                            continue
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,R38_SLOT_LOCK_FD=str(lock.fileno()))
                        for name in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES'):
                            if name in env:
                                env[name]=device
                        cmd=['bash','run.sh',roles[device],'--workers',os.environ.get('R38_WORKERS','8'),
                             '--microbatch',os.environ.get('R38_MICROBATCH','4')]
                        with (root()/'logs'/('device-'+device+'.log')).open('ab') as log:
                            children[device]=subprocess.Popen(cmd,cwd=here,env=env,
                                stdin=subprocess.DEVNULL,stdout=log,stderr=log,pass_fds=(lock.fileno(),))
                        print('device',device,roles[device],'started',flush=True)
                write(folder/'node-state.json',dict(running={d:dict(pid=p.pid,role=roles[d]) for d,p in children.items()}))
                time.sleep(10)
            for proc in children.values():
                proc.wait()
            print('all 279 device events completed',flush=True)
        finally:
            active=[p for p in children.values() if p.poll() is None]
            if active:
                (root()/'YIELD').touch()
                for proc in active:
                    proc.wait()
            lease.release()


if __name__=='__main__':
    os.umask(0o077)
    raise SystemExit(main())
