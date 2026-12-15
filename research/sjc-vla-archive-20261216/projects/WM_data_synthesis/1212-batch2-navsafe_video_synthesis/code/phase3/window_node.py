"""Bound one public-pool render task to 4.5 hours and stop only its own descendants."""
import argparse,datetime,os,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import read,atomic,process_identity
POOL=Path('/mnt/workspace/compute-pool/pools/main')

def group(pid):return int((Path('/proc')/str(pid)/'stat').read_text().split(') ',1)[1].split()[2])
def members(pgid,exclude):
    rows=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit() or int(path.name)==exclude:continue
        try:
            fields=(path/'stat').read_text().split(') ',1)[1].split()
            if fields[0]!='Z' and int(fields[2])==pgid:rows.append(int(path.name))
        except (OSError,ProcessLookupError):pass
    return rows
def marker(pid):
    items=(Path('/proc')/str(pid)/'environ').read_bytes().split(b'\0')
    return next((v.split(b'=',1)[1].decode() for v in items if v.startswith(b'COMPUTE_POOL_TASK=')),None)
def stop_children(pgid,task):
    records=[]
    for pid in members(pgid,os.getpid()):
        if marker(pid)!=task:raise ValueError('Unexpected process in task group')
        records.append(process_identity(pid))
    for identity in records:
        pid=identity['pid']
        if process_identity(pid)==identity and marker(pid)==task:os.kill(pid,signal.SIGTERM)
    end=time.monotonic()+30
    while members(pgid,os.getpid()) and time.monotonic()<end:time.sleep(.2)
    for pid in members(pgid,os.getpid()):
        identity=process_identity(pid)
        if marker(pid)!=task or group(pid)!=pgid:raise ValueError('Unexpected surviving process')
        if process_identity(pid)==identity:os.kill(pid,signal.SIGKILL)
    return records

def selftest_child():
    child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])
    time.sleep(.2);stop_children(os.getpgrp(),os.environ['COMPUTE_POOL_TASK']);child.wait(timeout=3)
    if members(os.getpgrp(),os.getpid()):raise ValueError('Descendant survived')
    print('DEADLINE_STOP_SELFTEST_PASS',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--target-job',required=True);p.add_argument('--seconds',type=float,default=16200)
    a,extra=p.parse_known_args();task=os.environ['COMPUTE_POOL_TASK'];claim=POOL/'claims'/task
    end=time.monotonic()+15
    while not (claim/'STARTED.json').exists():
        if time.monotonic()>end:raise ValueError('No public launch receipt')
        time.sleep(.1)
    start=read(claim/'STARTED.json');owner=read(claim/'OWNER.json');here=process_identity(os.getpid())
    if owner['instance_id']!=a.target_job or owner['node']!=a.target_job+'-master-0':raise ValueError('Wrong assigned node')
    if any(here[k]!=start['node_identity'][k] for k in ['boot','pid_namespace']):raise ValueError('Different node identity')
    if group(os.getpid())!=start['pgid']:raise ValueError('Different task process group')
    began=datetime.datetime.fromisoformat(start['time']).timestamp();deadline=began+a.seconds
    monotonic_end=time.monotonic()+max(0,deadline-time.time())
    a.output.mkdir(parents=True,exist_ok=True)
    state=dict(task=task,node=owner['node'],job=a.target_job,pgid=start['pgid'],start=start['time'],
        deadline=datetime.datetime.fromtimestamp(deadline,datetime.timezone.utc).isoformat(),seconds=a.seconds,status='RUNNING')
    atomic(a.output/'window.json',state)
    # This node is authorized for this bounded task and its subsequent release
    # or handoff. No unrelated task may start between render exit and sealing.
    subprocess.run(['/mnt/workspace/compute-pool/bin/pool','node','drain',owner['node']],check=True,stdout=subprocess.DEVNULL)
    command=['bash','code/run.sh','phase3/resume_node',str(a.manifest),str(a.output),*extra]
    child=subprocess.Popen(command)
    while child.poll() is None and time.monotonic()<monotonic_end:time.sleep(min(2,max(.01,monotonic_end-time.monotonic())))
    expired=child.poll() is None
    stopped=stop_children(start['pgid'],task) if expired else []
    code=child.wait(timeout=40)
    if members(start['pgid'],os.getpid()):raise ValueError('Render descendants still alive')
    status='WINDOW_PAUSED' if expired else 'SHARD_COMPLETE' if code==0 else 'ERROR'
    state.update(status=status,finished=datetime.datetime.now(datetime.timezone.utc).isoformat(),native_exit=code,stopped=stopped)
    atomic(a.output/'window.json',state)
    atomic(a.output/'pause/state.json',dict(task=task,node=owner['node'],pgid=start['pgid'],
        status='RENDER_CHILDREN_STOPPED',finished=time.time(),remaining_processes=[],window_status=status))
    print(status,task,flush=True)
    if status=='ERROR':raise SystemExit(1)

if __name__=='__main__':
    if '--self-test' in sys.argv:
        env=dict(os.environ,COMPUTE_POOL_TASK='wm-window-cpu-selftest')
        subprocess.run([sys.executable,__file__,'--self-test-child'],env=env,start_new_session=True,check=True)
    elif '--self-test-child' in sys.argv:selftest_child()
    else:main()
