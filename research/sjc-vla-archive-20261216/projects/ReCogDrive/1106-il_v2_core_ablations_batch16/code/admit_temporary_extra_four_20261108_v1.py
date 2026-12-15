"""Add authorized sixteen-hour nodes independently, preserving the active six-node queue."""
from pathlib import Path
import concurrent.futures,datetime,hashlib,json,re,shlex,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'resources/temporary_extra_four_20261108_v1'
QUEUE=Path('/mnt/workspace/compute-pool/pools/main')
sys.path.insert(0,'/mnt/workspace/ReCogDrive/1016-rl_representation_analysis/code')
from cloud_api import request
def read(p):
    for i in range(8):
        try:return json.loads(Path(p).read_text())
        except (OSError,json.JSONDecodeError):
            if i==7:raise
            time.sleep(min(3,.2*2**i))
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def save(p,d):
    p=Path(p);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def admit(job):
    import websocket
    node=job+'-master-0';cloud=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+job)
    assert cloud['Status']=='Running' and cloud.get('JobId',job)==job
    assert any(p['PodId']==node and p['Status']=='Running' for p in cloud['Pods'])
    duration=cloud.get('JobMaxRunningTimeMinutes',cloud.get('Settings',{}).get('JobMaxRunningTimeMinutes'));assert duration==960
    hello=read(QUEUE/'nodes'/node/'HELLO.json');live=read(QUEUE/'nodes'/node/'LIVE.json')
    assert hello['instance_id']==job and hello['node']==node and live['status']=='UNBOUND' and not live.get('tasks')
    assert len(hello['devices'])==16 and hello['cpu_count']>=160 and hello['memory_gb']>=1500
    response=request('pai-dlc','2020-12-03','GetWebTerminal','GET',f'/api/v1/jobs/{job}/pods/{node}/webterminal',{'IsShared':'true'})
    script=ROOT/'code/temporary_node_preflight_20261108_v1.py';command='python3 -u -B '+shlex.quote(str(script))
    marker='TEMP_NODE_PREFLIGHT_'+uuid.uuid4().hex;output='';started=time.monotonic();match=None
    connection=websocket.create_connection(response['WebTerminalUrl'],timeout=15,http_no_proxy=['*'])
    try:
        connection.send(json.dumps(dict(operation='stdin',data=command+f"\nprintf '\\n{marker}:%s\\n' \"$?\"\n")))
        while time.monotonic()-started<300:
            try:value=json.loads(connection.recv())
            except websocket.WebSocketTimeoutException:continue
            if value.get('operation')=='stdout':output+=value.get('data','')
            output=output.replace('\r','');match=re.search(r'\n'+marker+r':(\d+)\n',output)
            if match:break
    finally:connection.close()
    transcript=OUT/(job+'_PREFLIGHT.txt');transcript.write_text(output)
    assert match and match.group(1)=='0','Resource preflight must be inspected in its private transcript'
    gate=OUT/'node_preflight'/node/'ACCEPTANCE.json';assert read(gate)['status']=='PASS_TEMPORARY_16_GPU_ARITHMETIC_NCCL_AND_SHARED_MOUNTS'
    start=cloud.get('GmtRunningTime') or cloud.get('GmtStartTime');assert start,'Need authoritative actual running time for a short lease'
    start_time=datetime.datetime.fromisoformat(start.replace('Z','+00:00'));expires=(start_time+datetime.timedelta(minutes=duration)).isoformat()
    result=subprocess.run(['/mnt/workspace/compute-pool/bin/pool','bind','--job-id',job,'--node',node,
        '--reserve-cpus','1','--reserve-mem-gb','1','--expires-at',expires],capture_output=True,text=True)
    assert result.returncode==0,'Public bind failed; no shared control was changed'
    d=dict(status='PASS_TEMPORARY_EXTRA_NODE_REAL16_VERIFIED_AND_BOUND',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        job=job,node=node,JobMaxRunningTimeMinutes=duration,actual_running_UTC=start_time.isoformat(),expires_at=expires,
        preflight=ref(gate),transcript=ref(transcript),bind_receipt=json.loads(result.stdout),additional_not_replacement=True,
        no_global_pause_or_worker_restart=True,no_experiment_pinned=True)
    save(OUT/(job+'_ADMITTED.json'),d);return d
def safe_admit(job):
    try:return admit(job)
    except Exception as error:
        save(OUT/(job+'_ADMISSION_FAILED.json'),dict(status='TEMPORARY_NODE_ADMISSION_REQUIRES_ATTENTION',job=job,error_type=type(error).__name__))
        raise RuntimeError('Temporary node admission failed: '+job+' '+type(error).__name__) from None
def main():
    auth=read(OUT/'AUTHORIZED_NODES_V1.json');pending=set(auth['jobs']);done={};futures={};last_cloud_check=0
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        while pending or futures:
            for job in sorted(pending):
                node=job+'-master-0';h=QUEUE/'nodes'/node/'HELLO.json';p=QUEUE/'nodes'/node/'LIVE.json'
                if not h.exists() or not p.exists():continue
                live=read(p);age=time.time()-datetime.datetime.fromisoformat(live['time']).timestamp()
                if live['status']!='UNBOUND' or age>120:continue
                future=pool.submit(safe_admit,job);futures[future]=job;pending.remove(job)
                print('TEMPORARY_NODE_REAL16_PREFLIGHT_STARTED',job,flush=True)
            for future in list(futures):
                if not future.done():continue
                job=futures.pop(future);done[job]=future.result()
                print('TEMPORARY_NODE_ADMITTED_IMMEDIATELY',job,done[job]['expires_at'],flush=True)
            if pending and time.monotonic()-last_cloud_check>60:
                for job in sorted(pending):
                    cloud=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+job)
                    assert cloud['Status'] in ['Creating','Queuing','Bidding','EnvPreparing','SanityChecking','Running'],(job,'unexpected cloud terminal state')
                last_cloud_check=time.monotonic()
            save(OUT/'ADMISSION_LIVE.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),pending=sorted(pending),
                preflighting=sorted(futures.values()),admitted=sorted(done),old_six_not_changed=True))
            if pending or futures:time.sleep(15)
    save(OUT/'FOUR_EXTRA_ADMISSION_ACCEPTANCE_V1.json',dict(status='PASS_FOUR_EXTRA_SIXTEEN_HOUR_NODES_JOINED_EXISTING_SHARED_POOL',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),nodes=done,total_authorized_nodes=10,total_cards=160,
        old_six_preserved=True,no_experiment_bound_to_node=True,shared_queue_not_paused=True))
    print('ALL_FOUR_TEMPORARY_NODES_READY_TEN_NODES_160_CARDS',flush=True)
if __name__=='__main__':main()
