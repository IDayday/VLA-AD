"""Release verified own ranks that have only just started their next camera."""
import argparse,os,signal,time
from pathlib import Path
from pause_resume_node import read,atomic,process_identity,pgrp,marker,running

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--run',type=Path,required=True)
    a=p.parse_args();s=read(a.run/'pause/state.json')
    start=read(Path('/mnt/workspace/compute-pool/pools/main/claims')/a.task/'STARTED.json')
    here=process_identity(os.getpid())
    if s['task']!=a.task or s['pgid']!=start['pgid']:raise ValueError('Different task')
    if any(here[k]!=start['node_identity'][k] for k in ['boot','pid_namespace']):raise ValueError('Different node')
    selected=[]
    for rank in s['ranks']:
        pid=rank['pid']
        if not running(pid):continue
        if process_identity(pid)!=rank['identity'] or marker(pid)!=a.task or pgrp(pid)!=start['pgid']:
            raise ValueError('Rank identity changed')
        log=Path(rank['log']).read_text(errors='replace').splitlines()
        targets=[line.split(' ',1)[1] for line in log if line.startswith('START ')]
        target=targets[-1]
        steps=[int(line.split()[2]) for line in log if line.startswith('STEP '+target+' ')]
        step=steps[-1] if steps else 0
        if step>10:raise ValueError('Camera is no longer at an early step; keep boundary wait')
        selected.append(dict(pid=pid,identity=rank['identity'],camera=target,last_logged_step=step))
    atomic(a.run/'pause/early-release.json',dict(task=a.task,time=time.time(),ranks=selected,
        reason='User needs the node for other work. Previous videos are committed; abort only the newly started camera.'))
    for row in selected:
        if process_identity(row['pid'])!=row['identity'] or marker(row['pid'])!=a.task:raise ValueError('Rank identity changed')
        os.kill(row['pid'],signal.SIGTERM)
    print('EARLY_RANKS_RELEASED',len(selected),flush=True)
if __name__=='__main__':main()
