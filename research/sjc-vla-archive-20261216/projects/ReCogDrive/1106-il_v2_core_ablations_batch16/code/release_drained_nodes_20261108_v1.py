"""Explicitly authorized StopJob only after output and physical-idle gates."""
from pathlib import Path
import concurrent.futures,datetime,hashlib,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'resources/node_replacement_20261108_v1'
QUEUE=Path('/mnt/workspace/compute-pool/pools/main')
sys.path.insert(0,'/mnt/workspace/ReCogDrive/1016-rl_representation_analysis/code')
from cloud_api import request

def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def ref(p):return dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def get(job):
    d=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+job)
    assert d.get('JobId',job)==job
    return dict(job=job,status=d['Status'],end=d.get('GmtEndTime'),
        pods=[dict(pod=x['PodId'],status=x['Status']) for x in d.get('Pods',[])])

def stop(job):
    before=get(job);path=OUT/(job+'_STOP_REQUEST.json')
    if path.exists():return read(path)
    response={};error=None
    if before['status'] not in ['Stopping','Stopped','Failed','Succeeded']:
        assert before['status']=='Running',before
        try:
            d=request('pai-dlc','2020-12-03','StopJob','POST',f'/api/v1/jobs/{job}/stop')
            response={k:d[k] for k in ['RequestId','JobId'] if k in d}
        except Exception as e:
            error=type(e).__name__
            # Mutation responses can be ambiguous; observe before considering another request.
            observed=get(job)
            assert observed['status'] in ['Stopping','Stopped','Failed','Succeeded'],(job,error,observed)
    record=dict(status='STOP_REQUESTED_FOR_VERIFIED_DRAINED_USER_NODE',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        before=before,response=response,ambiguous_response_error_type=error)
    save(path,record);return record

def main():
    auth=read(OUT/'REPLACEMENT_AUTHORIZATION_V1.json')
    assert auth['explicit_user_authorizes_cloud_stop']
    assert read(QUEUE/'CONTROL.json')['status']=='PAUSED'
    gates=[OUT/'NATURAL_DRAIN_ACCEPTANCE_V1.json',OUT/'OUTPUT_PRESERVATION_ACCEPTANCE_V1.json',OUT/'PHYSICAL_IDLE_ACCEPTANCE_V1.json']
    for p in gates:assert read(p)['status'].startswith('PASS')
    jobs=[x['old'] for x in auth['ordered_replacements']]
    assert len(set(jobs))==6 and set(jobs).isdisjoint(x['new'] for x in auth['ordered_replacements'])
    save(OUT/'RELEASE_GATE_V1.json',dict(status='PASS_AUTHORIZED_OLD_NODE_RELEASE_GATES',
        authorization=ref(OUT/'REPLACEMENT_AUTHORIZATION_V1.json'),gates=[ref(p) for p in gates],jobs=jobs))
    with concurrent.futures.ThreadPoolExecutor(6) as workers:
        results=list(workers.map(stop,jobs))
    pending=set(jobs);states={};retired=[]
    while pending:
        assert read(QUEUE/'CONTROL.json')['status']=='PAUSED'
        for job in sorted(pending):
            d=get(job);states[job]=d
            if d['status'] not in ['Stopped','Failed','Succeeded']:continue
            assert not any(p['status'] in ['Running','EnvPreparing','Creating','SanityChecking'] for p in d['pods']),d
            p=OUT/(job+'_CLOUD_TERMINAL.json');save(p,d)
            cmd=['/mnt/workspace/compute-pool/bin/pool','node','retire',job+'-master-0','--confirm-stopped']
            r=subprocess.run(cmd,capture_output=True,text=True);assert r.returncode==0,(job,r.stdout,r.stderr)
            save(OUT/(job+'_RETIRED.json'),dict(status='RETIRED_AFTER_CONFIRMED_CLOUD_TERMINAL',cloud=ref(p),output=r.stdout))
            retired.append(job);pending.remove(job)
            print('OLD_NODE_RELEASED_AND_RETIRED',job,flush=True)
        save(OUT/'RELEASE_LIVE.json',dict(states=states,pending=sorted(pending),retired=retired))
        if pending:time.sleep(20)
    save(OUT/'OLD_SIX_RELEASE_ACCEPTANCE_V1.json',dict(
        status='PASS_OLD_SIX_NODES_VERIFIED_DRAINED_RELEASED_AND_RETIRED',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        release_gate=ref(OUT/'RELEASE_GATE_V1.json'),cloud_terminal=states,retired=retired,
        new_nodes_not_stopped=True,queue_remains_PAUSED_for_new_node_admission=True,
        task_definitions_and_outputs_not_deleted=True))
    print('ALL_OLD_SIX_RELEASED_NEW_NODE_ADMISSION_CAN_CONTINUE',flush=True)

if __name__=='__main__':main()
