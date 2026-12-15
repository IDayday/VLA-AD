"""Admit each authorized ready replacement independently; keep ordinary queue shared."""
from pathlib import Path
import concurrent.futures,datetime,hashlib,json,shlex,subprocess,sys,time,uuid,re
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'resources/node_replacement_20261108_v1'
QUEUE=Path('/mnt/workspace/compute-pool/pools/main')
sys.path.insert(0,'/mnt/workspace/ReCogDrive/1016-rl_representation_analysis/code')
from cloud_api import request

def read(p):
    for i in range(8):
        try:return json.loads(Path(p).read_text())
        except (OSError,json.JSONDecodeError):
            if i==7:raise
            time.sleep(min(3,.2*2**i))
def save(p,d):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def ref(p):return dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def admit(job):
    import websocket
    node=job+'-master-0';cloud=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+job)
    assert cloud['Status']=='Running' and cloud.get('JobId',job)==job
    duration=cloud.get('JobMaxRunningTimeMinutes',cloud.get('Settings',{}).get('JobMaxRunningTimeMinutes'))
    assert duration==4320,(job,duration)
    hello=read(QUEUE/'nodes'/node/'HELLO.json');live=read(QUEUE/'nodes'/node/'LIVE.json')
    assert hello['node']==node and hello['instance_id']==job and live['status']=='UNBOUND'
    assert len(hello['devices'])==16 and hello['cpu_count']>=160 and hello['memory_gb']>=1500
    assert not live.get('tasks')
    response=request('pai-dlc','2020-12-03','GetWebTerminal','GET',f'/api/v1/jobs/{job}/pods/{node}/webterminal',{'IsShared':'true'})
    script=ROOT/'code/replacement_node_preflight_20261108_v1.py'
    command='PYTHONDONTWRITEBYTECODE=1 python3 -u -B '+shlex.quote(str(script))
    marker='NEW_NODE_PREFLIGHT_'+uuid.uuid4().hex;output='';start=time.monotonic();match=None
    connection=websocket.create_connection(response['WebTerminalUrl'],timeout=15,http_no_proxy=['*'])
    try:
        connection.send(json.dumps(dict(operation='stdin',data=command+f"\nprintf '\\n{marker}:%s\\n' \"$?\"\n")))
        while time.monotonic()-start<300:
            try:message=json.loads(connection.recv())
            except websocket.WebSocketTimeoutException:continue
            if message.get('operation')=='stdout':output+=message.get('data','')
            output=output.replace('\r\r\n','\n').replace('\r\n','\n')
            match=re.search(r'\r?\n'+marker+r':(\d+)\r?\n',output)
            if match:break
    finally:connection.close()
    transcript=OUT/(job+'_PREFLIGHT_TERMINAL.txt');transcript.write_text(output)
    assert match and match.group(1)=='0',(job,'resource preflight failed; see transcript')
    gate=OUT/'new_node_preflight'/node/'ACCEPTANCE.json'
    assert read(gate)['status']=='PASS_REPLACEMENT_16_GPU_ARITHMETIC_NCCL_AND_SHARED_MOUNTS'
    start_time=cloud.get('GmtStartTime')
    if start_time:
        start_dt=datetime.datetime.fromisoformat(start_time.replace('Z','+00:00'))
        if start_dt.tzinfo is None:start_dt=start_dt.replace(tzinfo=datetime.timezone.utc)
    else:
        start_dt=datetime.datetime.fromisoformat(hello['time'])
    expires=(start_dt+datetime.timedelta(minutes=4320)).isoformat()
    command=['/mnt/workspace/compute-pool/bin/pool','bind','--job-id',job,'--node',node,
             '--reserve-cpus','1','--reserve-mem-gb','1','--expires-at',expires]
    result=subprocess.run(command,capture_output=True,text=True);assert result.returncode==0,(job,result.stdout,result.stderr)
    record=dict(status='PASS_REPLACEMENT_NODE_VERIFIED_AND_PUBLICLY_BOUND',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),job=job,node=node,
        preflight=ref(gate),terminal_transcript=ref(transcript),JobMaxRunningTimeMinutes=duration,
        expires_at=expires,bind_receipt=json.loads(result.stdout),no_experiment_bound_to_this_node=True)
    save(OUT/(job+'_ADMITTED.json'),record)
    return record

def safe_admit(job):
    try:return admit(job)
    except Exception as error:
        # Never include a transport exception that might carry a temporary URL.
        save(OUT/(job+'_ADMISSION_FAILED.json'),dict(status='ADMISSION_REQUIRES_ATTENTION',job=job,error_type=type(error).__name__))
        raise RuntimeError('Replacement admission failed for '+job+': '+type(error).__name__) from None

def main():
    while not (OUT/'OLD_SIX_RELEASE_ACCEPTANCE_V1.json').exists():time.sleep(30)
    auth=read(OUT/'REPLACEMENT_AUTHORIZATION_V1.json');jobs=[x['new'] for x in auth['ordered_replacements']]
    pending=set(jobs);done={};futures={};resumed=False
    with concurrent.futures.ThreadPoolExecutor(6) as executor:
        while pending or futures:
            for job in sorted(pending):
                node=job+'-master-0';hp=QUEUE/'nodes'/node/'HELLO.json';lp=QUEUE/'nodes'/node/'LIVE.json'
                if not hp.exists() or not lp.exists():continue
                live=read(lp)
                age=time.time()-datetime.datetime.fromisoformat(live['time']).timestamp()
                if live['status']!='UNBOUND' or age>120:continue
                future=executor.submit(safe_admit,job);futures[future]=job;pending.remove(job)
                print('NEW_NODE_PREFLIGHT_STARTED',job,flush=True)
            for future in list(futures):
                if not future.done():continue
                job=futures.pop(future);done[job]=future.result()
                print('NEW_NODE_ADMITTED',job,flush=True)
                if not resumed:
                    subprocess.run(['/mnt/workspace/compute-pool/bin/pool','control','RUNNING'],check=True,capture_output=True)
                    resumed=True
                    save(OUT/'QUEUE_RESUMED_AFTER_FIRST_VERIFIED_REPLACEMENT_V1.json',dict(
                        status='RUNNING_AFTER_OLD_SIX_RELEASED_AND_FIRST_NEW_NODE_VERIFIED',job=job,
                        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        no_wait_for_all_six_new_nodes=True,queued_scientific_priorities_unchanged=True))
                    print('SHARED_QUEUE_RESUMED_ON_FIRST_VERIFIED_NEW_NODE',job,flush=True)
            save(OUT/'NEW_ADMISSION_LIVE.json',dict(pending=sorted(pending),preflighting=sorted(futures.values()),
                admitted=sorted(done),queue_resumed=resumed))
            if pending or futures:time.sleep(15)
    save(OUT/'NEW_SIX_ADMISSION_ACCEPTANCE_V1.json',dict(
        status='PASS_NEW_SIX_VERIFIED_BOUND_AND_SHARED_QUEUE_RESUMED',nodes=done,
        goal_continues=True,all_tasks_and_priorities_preserved=True))
    print('ALL_SIX_REPLACEMENTS_ADMITTED_GOAL_CONTINUES',flush=True)

if __name__=='__main__':main()
