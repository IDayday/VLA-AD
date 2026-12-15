"""Narrow minute observer/admission chain for the user-provided second node."""
from b13_common import *
import argparse, fcntl, shlex

BASE=ROOT/'stage4_il_v1_clean/extension_K9_K10_v1/node_replacement_20261105'
JOB='dlc13uh8ujjlcn1n'; POD=JOB+'-master-0'
AUTH=BASE/'AUTHORIZED_V2.json'
OUT=BASE/'auto_intake_dlc13uh8ujjlcn1n_v1'
NODE=BASE/'nodes'/POD
REMOTE=ROOT/'frozen_code/r125/b13_smallk_node.py'
ADMIT=ROOT/'frozen_code/r127/b13_smallk_second_node.py'


def publish(status,**fields):
    row=dict(status=status,time=stamp(),pid=os.getpid(),job=JOB,pod=POD,**fields)
    atomic(OUT/'CURRENT.json',row)
    if status!=publish.previous:
        atomic(OUT/f'STATE_{time.time_ns()}.json',row,True)
        print('AUTHORIZED_NODE_INTAKE',status,flush=True)
        publish.previous=status
publish.previous=None


def run(script,args):
    result=subprocess.run([sys.executable,'-u','-B',str(script),*map(str,args)],
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    receipt=dict(time=stamp(),script=ref(script),arguments=list(map(str,args)),
        returncode=result.returncode,output=result.stdout)
    atomic(OUT/f'COMMAND_{time.time_ns()}.json',receipt,True)
    assert result.returncode==0, (script.name,result.returncode)


def remote(action):
    command=OUT/f'{action}.sh'
    command.write_text('python3 -u -B '+shlex.quote(str(REMOTE))+' '+action+
        ' --authorization '+shlex.quote(str(AUTH))+'\n')
    run(REMOTE,['remote','--job',JOB,'--authorization',AUTH,
        '--command-file',command,'--output',OUT/f'{action}_TERMINAL.json','--timeout','180'])


def main(a):
    check_code();assert JOB in read(AUTH)['jobs']
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'monitor.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.path.insert(0,str(B1/'code'))
        from cloud_api import request
        errors=0
        while True:
            try:
                job=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+JOB)
                cloud={k:job.get(k) for k in ['JobId','DisplayName','Status','GmtRunningTime','JobMaxRunningTimeMinutes']}
                errors=0
            except Exception as error:
                errors+=1;publish('QUERY_ERROR',error_type=type(error).__name__,consecutive=errors)
                if errors>=3:raise RuntimeError('Three cloud-query failures') from None
                time.sleep(a.poll_seconds);continue
            state=job['Status']
            if state in ['Stopped','Failed','Succeeded']:
                raise RuntimeError('Authorized node entered terminal state '+state)
            ready=state=='Running' and any(p['PodId']==POD and p['Status']=='Running' for p in job.get('Pods',[]))
            if not ready:
                publish('WAITING_'+state.upper(),cloud=cloud)
                time.sleep(a.poll_seconds);continue
            assert job['JobMaxRunningTimeMinutes']==4320
            if not (NODE/'PREFLIGHT.json').exists():
                publish('RUNNING_TARGET_PREFLIGHT',cloud=cloud);remote('probe')
            if not (NODE/'REGISTRATION.json').exists():
                publish('REGISTERING_LEGACY_QUEUE',cloud=cloud);run(ADMIT,['register'])
            if not (NODE/'RESIDENT_STARTED.json').exists():
                publish('ATTACHING_ORIGINAL_RESIDENT',cloud=cloud);remote('start')
            if not (NODE/'ADMISSION.json').exists():
                result=POOL/'results/b13_r127_second_node_real16.json'
                if result.exists():
                    assert read(result)['status']=='COMPLETE','True16 admission task failed'
                    publish('VERIFYING_TRUE16_SCIENTIFIC_PARITY',cloud=cloud);run(ADMIT,['gate'])
                else:
                    live=read(POOL/'nodes'/POD/'LIVE.json') if (POOL/'nodes'/POD/'LIVE.json').exists() else None
                    publish('WAITING_TRUE16_ADMISSION',cloud=cloud,live=live)
                    time.sleep(a.poll_seconds);continue
            if not (ROOT/'resources/submissions/r127_two_admitted_nodes_rebalance.json').exists():
                publish('REBINDING_ONLY_UNCLAIMED_OWN_TASKS',cloud=cloud);run(ADMIT,['rebalance'])
            receipt=dict(status='PASS_B13_AUTONOMOUS_SECOND_NODE_ADMISSION',time=stamp(),job=JOB,pod=POD,
                cloud=cloud,authorization=ref(AUTH),admission=ref(NODE/'ADMISSION.json'),
                rebalance=ref(ROOT/'resources/submissions/r127_two_admitted_nodes_rebalance.json'),
                no_inflight_interruption=True,no_global_control_change=True)
            atomic(OUT/'COMPLETE.json',receipt,True);publish(receipt['status'],cloud=cloud)
            return


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--poll-seconds',type=int,default=60);a=p.parse_args()
    assert a.poll_seconds>=30
    try:main(a)
    except Exception as error:
        OUT.mkdir(parents=True,exist_ok=True)
        atomic(OUT/'EVENT.json',dict(status='B13_SECOND_NODE_INTAKE_NEEDS_REVIEW',time=stamp(),job=JOB,
            error_type=type(error).__name__,detail=str(error)))
        raise
