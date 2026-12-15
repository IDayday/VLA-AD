"""Inspect or replace the two user-assigned, drained workers using their exact PID identities."""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import socket
import subprocess
import sys
import time
from checkpoint import TASK,read,save,digest,now
ALLOWED={'dlc15cu3grkqd5xb','dlczj2mff063pi2o'}
FACILITY=TASK.parents[1]/'compute-pool'
def info():
    node=socket.gethostname();job=node.removesuffix('-master-0')
    if job not in ALLOWED or node!=job+'-master-0':raise ValueError('Wrong Pod')
    pool=FACILITY/'pools/main';folder=pool/'nodes'/node
    hello=read(folder/'HELLO.json');live=read(folder/'LIVE.json')
    boot=read(folder/'BOOT.json');marker=boot['identity'];pid=marker['pid']
    proc=Path(f'/proc/{pid}');argv=[v.decode() for v in (proc/'cmdline').read_bytes().split(b'\0') if v]
    tick=(proc/'stat').read_text().rsplit(')',1)[1].split()[19]
    assert hello['instance_id']==live['instance_id']==job and marker['start_ticks']==tick
    assert marker['boot']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    processes=[]
    for d in Path('/proc').glob('[0-9]*'):
        try:args=[os.fsdecode(x) for x in (d/'cmdline').read_bytes().split(b'\0') if x]
        except (FileNotFoundError,ProcessLookupError):continue
        if not args or int(d.name)==os.getpid():continue
        files=[v for v in args if v.endswith(('.py','.sh')) and len(v)<230]
        labels=[v for v in files if any(k in v.lower() for k in ('qwen','compute-pool','edge','navsim','alpasim','hugsim','fill'))]
        if labels:processes.append(dict(pid=int(d.name),entry=labels[:2]))
    snap=dict(utc=now(),node=node,job=job,boot_id=marker['boot'],worker_pid=pid,start_ticks=tick,worker_argv=argv,worker_state=live['status'],
              tasks=[t['id'] for t in live['tasks']],drain=read(folder/'CONTROL.json')['drain'],processes=processes,
              devices=hello['devices'],cpu_limit=list(resource.getrlimit(resource.RLIMIT_CPU)),as_limit=list(resource.getrlimit(resource.RLIMIT_AS)))
    return job,node,pid,argv,snap
def main(mode):
    job,node,pid,argv,snap=info();out=TASK/'records/dedicated'
    prefix='-capacity' if mode.startswith('capacity-') else ''
    if mode.endswith('inspect'):
        save(out/(job+prefix+'-preflight.json'),snap);print(json.dumps(snap,ensure_ascii=False));return
    assert snap['worker_state']=='DRAINED' and snap['drain'] and not snap['tasks']
    if mode=='capacity-replace':assert str(TASK/'code/dedicated_worker.py') in argv
    else:assert str(FACILITY/'pool.py') in argv and 'worker' in argv
    assert read(out/(job+prefix+'-preflight.json'))['worker_pid']==pid
    assert read(out/(job+'-cloud.json'))['Status']=='Running'
    if snap['cpu_limit'][0]!=resource.RLIM_INFINITY or snap['as_limit'][0]!=resource.RLIM_INFINITY:raise ValueError('Use the ordinary platform training shell')
    # A fresh pool heartbeat, PID, kernel start time and exact worker executable were all verified above.
    pfd=os.pidfd_open(pid);signal.pidfd_send_signal(pfd,signal.SIGTERM);os.close(pfd)
    for _ in range(45):
        if not Path(f'/proc/{pid}').exists():break
        time.sleep(1)
    else:raise RuntimeError(f'Old worker {pid} has not completed graceful shutdown')
    new=TASK/'code/dedicated_worker.py';logfile=TASK/'work'/(job+'-dedicated.log')
    with logfile.open('a') as log:
        child=subprocess.Popen([sys.executable,'-u','-B',new],cwd=TASK,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(out/(job+prefix+'-handover.json'),dict(utc=now(),old=pid,new=child.pid,worker=digest(new),log=str(logfile),preflight=snap))
    print('Started project worker',job,child.pid)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['inspect','replace','capacity-inspect','capacity-replace']);main(p.parse_args().mode)
