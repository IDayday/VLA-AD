"""Admission and scoped terminal access for the user-authorized replacement."""
from b13_common import *
import argparse, socket, re, fcntl

BASE=ROOT/'stage4_il_v1_clean/extension_K9_K10_v1/node_replacement_20261105'
AUTH=BASE/'AUTHORIZED.json'


def execute(job,command,timeout=180):
    assert job in read(AUTH)['jobs']
    sys.path.insert(0,str(B1/'code'))
    from cloud_api import request
    import websocket
    config=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+job)
    assert config['Status']=='Running'
    pod=next(p for p in config['Pods'] if p['PodId']==job+'-master-0' and p['Status']=='Running')
    response=request('pai-dlc','2020-12-03','GetWebTerminal','GET',f'/api/v1/jobs/{job}/pods/{pod["PodId"]}/webterminal',{'IsShared':'true'})
    connection=None;output='';marker='B13_NODE_EXIT_'+uuid.uuid4().hex;started=time.monotonic()
    try:
        connection=websocket.create_connection(response['WebTerminalUrl'],timeout=15,http_no_proxy=['*'])
        connection.send(json.dumps(dict(operation='stdin',data=command+f"\nprintf '\\n{marker}:%s\\n' \"$?\"\n")))
        while time.monotonic()-started<timeout:
            connection.settimeout(min(15,max(1,timeout-(time.monotonic()-started))))
            try:message=json.loads(connection.recv())
            except websocket.WebSocketTimeoutException:continue
            if message.get('operation')=='stdout':output+=message.get('data','')
            found=re.search(r'(?:\r?\n)'+marker+r':(\d+)(?:\r?\n)',output)
            if found:return dict(status='PASS' if found.group(1)=='0' else 'COMMAND_FAILED',time=stamp(),job=job,pod=pod['PodId'],exit_code=int(found.group(1)),seconds=time.monotonic()-started,output=output,command_sha256=hashlib.sha256(command.encode()).hexdigest(),terminal_url_saved=False)
        raise TimeoutError('Scoped terminal deadline exceeded')
    except Exception as error:
        raise RuntimeError('Container terminal failed: '+type(error).__name__) from None
    finally:
        if connection is not None:connection.close()


def probe(a):
    pod=socket.gethostname();assert pod in read(AUTH)['allowed_pods']
    environment('smallk_node_admission/'+pod)
    import torch,numpy as np
    assert torch.cuda.is_available() and torch.cuda.device_count()==16
    devices=[]
    for i in range(16):
        with torch.cuda.device(i):
            free,total=torch.cuda.mem_get_info();x=torch.arange(16,dtype=torch.float32,device=f'cuda:{i}')
            assert float((x*x).sum())==1240;del x;torch.cuda.empty_cache()
            devices.append(dict(index=i,name=torch.cuda.get_device_name(i),free=free,total=total))
    assert all(d['free']>90*(1<<30) for d in devices)
    assert len(os.sched_getaffinity(0))>=112
    meta=read(ROOT/'stage4_il_v1_clean/DATA.json')
    assert [len(meta['indices'][p]) for p in ['TRAIN','TUNE','TEST']]==[85813,17475,12146]
    folder=BASE/'nodes'/pod;folder.mkdir(parents=True,exist_ok=True)
    atomic(folder/'SHARED_WRITE_CHECK.json',dict(time=stamp(),pod=pod,nonce=uuid.uuid4().hex),True)
    checkpoint=read(ROOT/'stage4_il_v1_clean/extension_K9_K10_v1/resource_expiry_handoff_v1/PRESERVATION_ACCEPTANCE.json')
    assert len(checkpoint['completed_A_checkpoints'])==12
    d=dict(status='PASS_B13_SMALLK_REPLACEMENT_NODE_PREFLIGHT',time=stamp(),pod=pod,job=pod.removesuffix('-master-0'),
        python=sys.executable,torch=torch.__version__,devices=devices,cpu_affinity=len(os.sched_getaffinity(0)),
        mounts=[dict(path=str(p),resolved=str(p.resolve()),readable=os.access(p,os.R_OK),filesystem_readonly=bool(os.statvfs(p).f_flag&os.ST_RDONLY)) for p in [W,Path('/mnt/data'),Path('/mnt/yehr_workspace')]],
        shared_manifest_read=True,shared_write_roundtrip=True,all16_devices_arithmetic=True,scientific_real16_gate_still_required=True)
    atomic(folder/'HELLO.json',d,True);atomic(folder/'PREFLIGHT.json',d,True)
    print('NODE_PREFLIGHT_PASS',pod,16,flush=True)


def start(a):
    pod=socket.gethostname();folder=BASE/'nodes'/pod
    assert read(folder/'PREFLIGHT.json')['status']=='PASS_B13_SMALLK_REPLACEMENT_NODE_PREFLIGHT'
    node=next(r for r in read(POOL/'REGISTRY.json')['nodes'] if r['pod']==pod)
    assert node['job']==pod.removesuffix('-master-0')
    nf=POOL/'nodes'/pod;nf.mkdir(parents=True,exist_ok=True)
    with (nf/'resident.lock').open('a+') as lock:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source=W/'1021-representation_distillation_batch4/stage2_local_distillation/code/s2_shared_resident_v2.py'
    with (folder/'RESIDENT.log').open('x') as log:
        child=subprocess.Popen([sys.executable,'-u','-B',str(source),'--pool',str(POOL),'--poll-seconds','15'],cwd=W,
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    atomic(folder/'RESIDENT_STARTED.json',dict(status='B13_ORIGINAL_RESIDENT_ATTACHED',time=stamp(),pod=pod,pid=child.pid,source=ref(source)),True)
    print('ORIGINAL_SHARED_RESIDENT_ATTACHED',pod,child.pid,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['probe','start','remote']);p.add_argument('--job');p.add_argument('--command-file');p.add_argument('--output');p.add_argument('--timeout',type=int,default=180);p.add_argument('--authorization');a=p.parse_args()
    if a.authorization:
        AUTH=Path(a.authorization).resolve();assert AUTH.is_relative_to(ROOT)
    if a.action=='remote':
        path=Path(a.command_file).resolve();assert path.is_relative_to(ROOT)
        result=execute(a.job,path.read_text(),a.timeout);atomic(a.output,result,True)
        print(json.dumps({k:result[k] for k in ['status','pod','exit_code','seconds']}),flush=True);assert result['exit_code']==0
    else:globals()[a.action](a)
