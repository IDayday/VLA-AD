"""Authorized nodes only; sanitize transport errors and never persist terminal URLs."""
from s215_common_v1 import *
import concurrent.futures,re,shlex
sys.path.insert(0,str(W/'1016-rl_representation_analysis/code'))
from cloud_api import request
def one(job):
    import websocket
    node=job+'-master-0';state=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+job)
    assert state['Status']=='Running'
    response=request('pai-dlc','2020-12-03','GetWebTerminal','GET',f'/api/v1/jobs/{job}/pods/{node}/webterminal',{'IsShared':'true'})
    log=ROOT/'resources/utilization_probe_logs'/f'{job}_v2.log';log.parent.mkdir(parents=True,exist_ok=True);assert not log.exists()
    command='python3 -u -B '+shlex.quote(str(ROOT/'code/utilization_readonly_probe_v1.py'))+' > '+shlex.quote(str(log))+' 2>&1'
    marker='UTIL_SAMPLE_EXIT_'+uuid.uuid4().hex;output='';connection=websocket.create_connection(response['WebTerminalUrl'],timeout=15,http_no_proxy=['*'])
    try:
        connection.send(json.dumps(dict(operation='stdin',data=command+f"\nprintf '\\n{marker}:%s\\n' \"$?\"\n")))
        started=time.monotonic();match=None
        while time.monotonic()-started<120:
            try:value=json.loads(connection.recv())
            except websocket.WebSocketTimeoutException:continue
            if value.get('operation')=='stdout':output+=value.get('data','')
            output=output.replace('\r','');match=re.search(r'\n'+marker+r':(\d+)\n',output)
            if match:break
    finally:connection.close()
    assert match and match.group(1)=='0',('remote_probe_exit',match.group(1) if match else 'no_exit',str(log))
    parsed=re.findall(r'(?:^|\n)UTILIZATION_RESOURCE_SAMPLE_JSON=(\{[^\r\n]+\})',log.read_text())
    assert len(parsed)==1,('JSON_payload_missing',str(log));d=json.loads(parsed[0]);assert d['node']==node,('hostname_mismatch',d['node'],node);return d
def safe(job):
    try:return one(job)
    except Exception as e:return dict(node=job,status='READ_ONLY_PROBE_REQUIRES_ATTENTION',error_type=type(e).__name__,safe_assertion=str(e) if isinstance(e,AssertionError) else None)
if __name__=='__main__':
    nodes=read(B16/'resources/node_replacement_20261108_v1/NEW_SIX_ADMISSION_ACCEPTANCE_V1.json')['nodes']
    with concurrent.futures.ThreadPoolExecutor(6) as pool:rows=list(pool.map(safe,sorted(nodes)))
    save(ROOT/'resources/UTILIZATION_HOST_AND_MEMORY_SAMPLE_V2.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        user_observation=dict(mean_GPU_compute_percent=68,maximum_observed_GPU_compute_percent=78),rows=rows,
        read_only=True,no_queued_or_inflight_computation_modified=True))
    print(json.dumps(rows),flush=True)
