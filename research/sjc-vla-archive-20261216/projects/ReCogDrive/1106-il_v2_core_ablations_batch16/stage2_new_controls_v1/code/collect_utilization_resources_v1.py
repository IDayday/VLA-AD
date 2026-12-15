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
    command='python3 -u -B '+shlex.quote(str(ROOT/'code/utilization_readonly_probe_v1.py'))
    marker='UTIL_SAMPLE_EXIT_'+uuid.uuid4().hex;output='';connection=websocket.create_connection(response['WebTerminalUrl'],timeout=15,http_no_proxy=['*'])
    try:
        connection.send(json.dumps(dict(operation='stdin',data=command+f"\nprintf '\\n{marker}:%s\\n' \"$?\"\n")))
        started=time.monotonic();match=None
        while time.monotonic()-started<120:
            try:value=json.loads(connection.recv())
            except websocket.WebSocketTimeoutException:continue
            if value.get('operation')=='stdout':output+=value.get('data','')
            output=output.replace('\r\r\n','\n').replace('\r\n','\n');match=re.search(r'\n'+marker+r':(\d+)\n',output)
            if match:break
    finally:connection.close()
    assert match and match.group(1)=='0'
    parsed=re.findall(r'(?:^|\n)UTILIZATION_RESOURCE_SAMPLE_JSON=(\{[^\r\n]+\})',output)
    assert len(parsed)==1;d=json.loads(parsed[0]);assert d['node']==node;return d
def safe(job):
    try:return one(job)
    except Exception as e:return dict(node=job,status='READ_ONLY_PROBE_REQUIRES_ATTENTION',error_type=type(e).__name__)
if __name__=='__main__':
    nodes=read(B16/'resources/node_replacement_20261108_v1/NEW_SIX_ADMISSION_ACCEPTANCE_V1.json')['nodes']
    with concurrent.futures.ThreadPoolExecutor(6) as pool:rows=list(pool.map(safe,sorted(nodes)))
    save(ROOT/'resources/UTILIZATION_HOST_AND_MEMORY_SAMPLE_V1.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        user_observation=dict(mean_GPU_compute_percent=68,maximum_observed_GPU_compute_percent=78),rows=rows,
        read_only=True,no_queued_or_inflight_computation_modified=True))
    print(json.dumps(rows),flush=True)
