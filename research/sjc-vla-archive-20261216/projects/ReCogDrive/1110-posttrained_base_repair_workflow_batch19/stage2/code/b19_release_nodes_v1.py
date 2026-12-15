"""User-authorized six-node release, gated by science and task completion.

Default preflight is read-only. Never stop an instance with a live task, change
global queue control, expose credentials, or remove scientific outputs.
"""
from b19_common import *
import argparse, subprocess
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(W/'1016-rl_representation_analysis/code'))
from cloud_api import request

POOL=Path('/mnt/workspace/compute-pool/pools/main')
CLI='/mnt/workspace/compute-pool/bin/pool'
FOLDER=ROOT/'resources/resource_release_v1'
TERMINAL={'Stopped','Failed','Succeeded','Cancelled','Canceled','Deleted'}


def once(path, data):
    if not Path(path).exists():save(path,data)


def cloud(job):
    raw=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+job)
    assert raw['JobId']==job
    # UserCommand, environment and access material are deliberately excluded.
    fields=['JobId','DisplayName','Status','GmtCreateTime','GmtStartTime','GmtEndTime','JobMaxRunningTimeMinutes']
    return {k:raw[k] for k in fields if k in raw}


def authorized():
    a=read(ROOT/'resources/FINAL_RELEASE_AUTHORIZATION_V1.json')
    assert a['status']=='USER_AUTHORIZED_RELEASE_AFTER_BATCH19_REMAINING_SCIENCE_ACCEPTED'
    rows=read(ROOT/'resources/NODE_AUTHORIZATION_V1.json')['nodes']
    assert {x['job'] for x in rows}==set(a['job_ids']) and len(rows)==6
    for row in rows:
        bind=read(POOL/'bindings'/(row['node']+'.json'))
        assert bind['instance_id']==row['job'] and row['node']==row['job']+'-master-0'
        assert bind['shared_id']==row['HELLO']['shared_id']
    return rows


def preflight():
    rows=authorized()
    with ThreadPoolExecutor(6) as executor:states=list(executor.map(cloud,[r['job'] for r in rows]))
    path=FOLDER/('PREFLIGHT_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json')
    save(path,dict(status='READ_ONLY_SIX_AUTHORIZED_CLOUD_IDENTITIES_CHECKED',time=stamp(),nodes=states,
        no_drain_stop_retirement_or_scientific_mutation=True))
    print('RELEASE_PREFLIGHT',[(x['JobId'],x['Status']) for x in states],flush=True)


def science_closed():
    for branch in BRANCHES:
        p=branch_root(branch)/'acceptance/FULL_RESULTS_V1.json'
        assert read(p)['status']=='PASS_B19_FULL_OWN_BASE_WORKFLOW_ACCEPTANCE',branch
    b16=W/'1106-il_v2_core_ablations_batch16/stage2_vlm_posttraining_distillation_v1'
    assert (b16/'acceptance/ALL_18_AND_REPORT_COMPLETE.json').exists()
    assert read(ROOT/'analysis/PER_ROUTE_COSTS_V1.json')['status'].startswith('PASS')
    # Required CPU analyses must also be complete before removing their workers.
    pending=[]
    for p in (POOL/'tasks').glob('b19_s2_*.json'):
        t=read(p)
        if t['group']!='b19_stage2_v1':continue
        end=POOL/'results'/(t['id']+'.json')
        if not end.exists() or read(end)['status']!='COMPLETE':pending.append(t['id'])
    assert not pending,('required_tasks_not_complete',pending)


def node_idle(row):
    live=read(POOL/'nodes'/row['node']/'LIVE.json')
    age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(live['time'])).total_seconds()
    assert age<120 and live['instance_id']==row['job']
    assert not live.get('tasks') and not live.get('unresolved'),(row['node'],live.get('tasks'),live.get('unresolved'))
    assert live['status'] in ['DRAINED','DRAINING'],(row['node'],live['status'])
    return live


def release():
    rows=authorized();science_closed()
    # The private fill controller must already have stopped; no new auxiliary
    # tasks may be submitted while draining. This is checked, never assumed.
    aux=ROOT/'auxiliary_gpu_fill_v1'
    control=read(aux/'CONTROL.json');assert not control['enabled']
    live=read(aux/'LIVE.json');pid=live['pid']
    assert not (Path('/proc')/str(pid)).exists(),'stop the verified private fill controller first'
    once(FOLDER/'RELEASE_GATES_V1.json',dict(status='PASS_SEVEN_SCIENTIFIC_ROUTES_AND_PUBLIC_TASKS_CLOSED',time=stamp(),
        authorization=ref(ROOT/'resources/FINAL_RELEASE_AUTHORIZATION_V1.json'),no_required_remaining_tasks=True))
    initial={row['job']:cloud(row['job']) for row in rows}
    for row in rows:
        if initial[row['job']]['Status'] not in TERMINAL:
            subprocess.run([CLI,'node','drain',row['node']],check=True,capture_output=True,text=True)
    # Wait under a foreground terminal; do not convert a stale heartbeat into
    # proof that a worker or another thread's task has stopped.
    for attempt in range(20):
        try:
            idle=[node_idle(row) for row in rows if initial[row['job']]['Status'] not in TERMINAL]
            break
        except AssertionError:
            if attempt==19:raise
            time.sleep(15)
    once(FOLDER/'DRAINED_IDLE_V1.json',dict(status='PASS_ALL_SIX_DRAINED_WITH_NO_TASKS',time=stamp(),nodes=idle))
    for row in rows:
        job=row['job'];before=cloud(job);once(FOLDER/job/'BEFORE.json',before)
        if before['Status'] not in TERMINAL:
            node_idle(row)
            if (FOLDER/job/'STOP_RESPONSE.json').exists() or (FOLDER/job/'STOP_RESPONSE_UNKNOWN.json').exists():
                continue
            try:
                response=request('pai-dlc','2020-12-03','StopJob','POST','/api/v1/jobs/'+job+'/stop')
                safe={k:response[k] for k in ['RequestId','JobId'] if k in response}
                once(FOLDER/job/'STOP_RESPONSE.json',dict(status='STOP_REQUEST_ACCEPTED',response=safe,time=stamp()))
            except Exception as error:
                # A timeout/empty accepted response is ambiguous; query the job
                # instead of silently submitting a duplicate stop operation.
                once(FOLDER/job/'STOP_RESPONSE_UNKNOWN.json',dict(status='STOP_RESPONSE_REQUIRES_STATE_CONFIRMATION',
                    exception_type=type(error).__name__,sanitized_API_error=str(error) if isinstance(error,RuntimeError) else None,time=stamp()))
                if isinstance(error,RuntimeError):raise
            print('NODE_STOP_REQUESTED',job,flush=True)
    for attempt in range(120):
        states=[cloud(row['job']) for row in rows]
        save(FOLDER/'LIVE.json',dict(status='WAITING_FOR_CLOUD_TERMINAL_STATES',time=stamp(),states=states),replace=True)
        if all(x['Status'] in TERMINAL for x in states):break
        if attempt==119:raise RuntimeError('Some instances have not reached a verified terminal state.')
        time.sleep(30)
    for row, state in zip(rows,states):
        assert state['JobId']==row['job'] and state['Status'] in TERMINAL
        once(FOLDER/row['job']/'TERMINAL.json',state)
        subprocess.run([CLI,'node','retire',row['node'],'--confirm-stopped'],check=True,capture_output=True,text=True)
    once(ROOT/'acceptance/RESOURCE_RELEASE_V1.json',dict(status='PASS_SIX_USER_AUTHORIZED_DLC_INSTANCES_RELEASED_AND_RETIRED',
        time=stamp(),states=states,release_gate=ref(FOLDER/'RELEASE_GATES_V1.json'),queue_and_scientific_outputs_retained=True,
        report_can_be_finished_on_DSW=True,no_foreign_tasks_or_global_queue_controls_modified=True))
    print('B19_SIX_NODES_RELEASED',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['preflight','release'])
    a=parser.parse_args();globals()[a.mode]()
