"""Confirm an empty task group, with a deadline-only fallback stop if needed."""
import argparse,datetime,os,signal,sys,time
from pathlib import Path
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import read,atomic,process_identity
from window_node import members,marker,group
def main():
    p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('output',type=Path);p.add_argument('--force-deadline',action='store_true');a=p.parse_args()
    claim=Path('/mnt/workspace/compute-pool/pools/main/claims')/a.task
    start=read(claim/'STARTED.json');owner=read(claim/'OWNER.json');here=process_identity(os.getpid())
    plan=read(Path(__file__).resolve().parents[2]/'work/phase3/dlc-run/window-20261214/plan.json')
    assignment=next(n for n in plan['nodes'] if n['id']==a.task)
    if assignment['target_job']!=owner['instance_id']:raise ValueError('Task is not on its authorized node')
    if any(here[k]!=start['node_identity'][k] for k in ['boot','pid_namespace']):raise ValueError('Different node')
    left=members(start['pgid'],-1)
    if left:
        deadline=datetime.datetime.fromisoformat(start['time']).timestamp()+16200
        if not a.force_deadline or time.time()<deadline:raise ValueError('Task group still active')
        for sig,wait in [(signal.SIGTERM,30),(signal.SIGKILL,10)]:
            identities=[]
            for pid in members(start['pgid'],-1):
                identity=process_identity(pid)
                if identity is None:continue
                try:
                    if marker(pid)!=a.task:raise ValueError('Unexpected process marker')
                except FileNotFoundError:continue
                identities.append(identity)
            for identity in identities:
                pid=identity['pid']
                try:
                    if process_identity(pid)==identity and marker(pid)==a.task and group(pid)==start['pgid']:os.kill(pid,sig)
                except ProcessLookupError:pass
            end=time.monotonic()+wait
            while members(start['pgid'],-1) and time.monotonic()<end:time.sleep(.25)
            if not members(start['pgid'],-1):break
    if members(start['pgid'],-1):raise ValueError('Task group survived stop')
    atomic(a.output/'pause/state.json',dict(task=a.task,node=owner['node'],pgid=start['pgid'],status='PAUSED_GROUP_EMPTY',
        finished=time.time(),remaining_processes=[],node_identity=start['node_identity'],forced_at_deadline=a.force_deadline))
    admission=Path(assignment['marker'])
    if admission.exists():
        if read(admission)['job']!=owner['instance_id']:raise ValueError('Admission marker is not ours')
        admission.unlink()
    print('PAUSED_GROUP_EMPTY',a.task,flush=True)
if __name__=='__main__':main()
