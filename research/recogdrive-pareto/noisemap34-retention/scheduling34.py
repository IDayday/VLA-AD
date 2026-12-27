"""User-authorized resource priority: finish R32, hand off a, prefer R34.

Only producer completion flags and progress are used. No model outcome is read
for scheduling. This creates no cloud job and never deletes a saved artifact.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

sys.path[:0]=[str(Path(__file__).resolve().parent.parent/p) for p in
              ('noisemap33-replay','noisemap32-dial','noisemap28-research')]

from cloud34 import api,records,poll,remember
from engine34 import root,put
from queue34 import jobs

HERE=Path(__file__).resolve().parent


def read(path,default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[0]!='Z'
    except OSError:
        return False


def busy(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def old(node):
    return Path(os.environ['RUNTIME32'])/node


def node_done(node,arms):
    state=read(old(node)/'seed901931/queue.json',{})
    done=state.get('finished',{})
    expected=list(arms)+[f'dev/{a}/{e:02}' for a in arms for e in range(1,21)]+[
        f'extra/{a}/20' for a in arms]
    return all(done.get(k)==0 for k in expected)


def remote(job,argv):
    result=subprocess.run(['pai-dsw','connect','exec',job,'-o','json','--timeout','45s','--',*argv],
                           capture_output=True,text=True,timeout=58)
    value=json.loads(result.stdout)
    if value.get('Code')!='Success' or value.get('ExecutionState')!='completed':
        put(root()/'private/remote-last.json',{k:value.get(k) for k in
            ('Code','ExecutionState','RemoteExitCode','Stage','RequestId')})
        raise RuntimeError('remote execution '+str(value.get('Code'))+' '+str(value.get('ExecutionState')))
    return value


def cloud_stop(job):
    api('StopJob','POST',path='/api/v1/jobs/'+job+'/stop')


def adopt_node_a(state):
    """Called only after all B/D/F training and their evaluations completed."""
    if state.get('handoff')=='running':
        owner=read(root()/'private/primary-owner.json',{})
        if owner.get('state')=='completed':
            cloud_stop(os.environ['R32_A_JOB'])
            state['handoff']='released'
            state['reason']='R34 finished on inherited a; allocation released'
        return
    if state.get('handoff')=='released':
        return
    if not node_done('a','BDF') or busy(old('a')/'node.lock'):
        return
    allocated=records()
    primary=[v for k,v in allocated.items() if k!='handoff-a']
    original=os.environ['R32_A_JOB']
    if any(v.get('status') in ('Running','Starting','Preparing') for v in primary):
        cloud_stop(original)
        state['handoff']='released'
        state['reason']='R34 independent allocation already starting; release completed R32 a'
        return
    # Use the completed original allocation to avoid waiting behind unrelated
    # queued reservations. Cancel only the existing queued R34 job first.
    for entry in primary:
        actual=api('GetJob',path='/api/v1/jobs/'+entry['job_id'])
        status=actual['Status']
        if status in ('Queuing','Creating','Pending'):
            cloud_stop(entry['job_id'])
            state['handoff']='waiting_existing_R34_cancellation'
            put(root()/'private/scheduling.json',state)
            return
        if status not in ('Stopped','Failed','Succeeded','Deleted'):
            return
    args=['python','-B',os.environ['R32_A_RESERVE_CONTROL'],'pause','--slot',
          os.environ.get('R32_A_RESERVE_SLOT','a'),'--wait-seconds','40']
    paused=remote(original,args)
    if paused.get('RemoteExitCode')!=0:
        raise RuntimeError('original node load has not yielded')
    command=['bash',str(HERE/'allocation34.sh'),str(root()/'environment.sh'),'r34-handoff-a']
    # The shared primary lock is also held by allocation34/node34, including
    # across its dispatcher retries. This launch has only one producer.
    script=("import subprocess,pathlib; o=pathlib.Path("+repr(str(root()))+"); "
            "f=(o/'logs'/'handoff-a.log').open('ab'); "
            "p=subprocess.Popen("+repr(command)+",stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True); "
            "(o/'private'/'handoff-a.pid').write_text(str(p.pid)+'\\n'); print(p.pid)")
    state['handoff']='launch_requested'
    put(root()/'private/scheduling.json',state)
    launched=remote(original,['python','-c',script])
    if launched.get('RemoteExitCode')!=0:
        raise RuntimeError('R34 handoff launch returned nonzero')
    allocated=records()
    allocated['handoff-a']=dict(job_id=original,name='R32 a allocation reassigned after completion',
        status='Running',devices=16,cpus=176,train_slots=[4,4],inference_devices=8)
    remember({'handoff-a':allocated['handoff-a']})
    state['handoff']='running'
    state['reason']='completed R32 a reused for the existing R34 task root; queued duplicate stopped'


def ready34():
    a=argparse.Namespace(seed=901931,shards=8,workers=1)
    for job in jobs(a):
        if job.lane!='device' or (root()/'private/tasks'/(job.name+'.done')).exists():
            continue
        if not all(n.exists() for n in job.needs):
            continue
        if busy(root()/'private/tasks'/(job.name+'.lock')):
            continue
        # A decoded probe waiting for D0 is CPU aggregation, not device work.
        if (root()/'private/tasks'/(job.name+'.decode')).exists():
            continue
        return True
    return False


def ready33():
    import sys
    folder=Path(os.environ['R33_DIR'])
    sys.path.insert(0,str(folder))
    from jobs import agenda,read_states
    states=read_states()
    for job in agenda('device',(5,10,15,20),('dev','extra'),'ABCDEF'):
        if job.dest.exists() or not job.ready(states):
            continue
        if not busy(Path(os.environ['OUT33'])/'locks'/(job.name+'.lock')):
            return True
    return False


def local_launch(kind):
    if kind=='R34':
        cmd=['nice','-n','15','bash',str(HERE/'run.sh'),'queue','--worker','local-priority',
             '--shards','8','--devices','0','--workers','1','--cpu','1']
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0')
        cwd=HERE
    else:
        env_file=Path(os.environ['OUT33'])/'environment.sh'
        script='source '+shlex.quote(str(env_file))+'; exec bash run.sh device --name opportunistic'
        cmd=['bash','-c',script]
        env=dict(os.environ)
        cwd=Path(os.environ['R33_DIR'])
    with (root()/'logs'/('local-'+kind+'.log')).open('ab') as log:
        proc=subprocess.Popen(cmd,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    put(root()/'private/local-owner.json',dict(kind=kind,pid=proc.pid))
    return dict(kind=kind,pid=proc.pid)


def main():
    folder=root()/'private'
    with (folder/'scheduling.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=read(folder/'scheduling.json',dict(handoff='waiting_R32_a'))
        local=read(folder/'local-owner.json',{})
        initial=root()/'local-priority.pid'
        if not local and initial.exists():
            local=dict(kind='R34',pid=int(initial.read_text()))
            put(folder/'local-owner.json',local)
        last_cloud=0
        while True:
            try:
                now=time.monotonic()
                if now-last_cloud>60:
                    poll()
                    last_cloud=now
                # Once launch was sent, observe its shared owner rather than
                # blindly sending another remote Popen after an unknown result.
                if state.get('handoff')=='launch_requested':
                    owner=read(folder/'primary-owner.json',{})
                    if owner.get('worker')=='r34-handoff-a' and owner.get('state')=='running':
                        allocated=records()
                        allocated['handoff-a']=dict(job_id=os.environ['R32_A_JOB'],name='R32 a reassigned',
                            status='Running',devices=16,cpus=176,train_slots=[4,4],inference_devices=8)
                        remember({'handoff-a':allocated['handoff-a']})
                        state['handoff']='running'
                else:
                    adopt_node_a(state)
                need=ready34()
                flag=Path(os.environ['OUT33'])/'state/device-yield'
                if need:
                    flag.touch()
                elif flag.exists():
                    flag.unlink()
                if local and not alive(local['pid']):
                    local={}
                if not local:
                    if need:
                        local=local_launch('R34')
                    elif ready33():
                        local=local_launch('R33')
                state['local']=dict(kind=local.get('kind','idle'))
                state['R33_device_policy']='opportunistic, yield at saved rows when R34 needs work'
                state['R32_A']='continues full 20 epochs; not a dependency of R34 handoff'
                put(folder/'scheduling.json',state)
                put(root()/'public/status/scheduling.json',state)
            except Exception as error:
                print('scheduling',type(error).__name__,str(error),flush=True)
            time.sleep(10)


if __name__=='__main__':
    os.umask(0o077)
    main()
