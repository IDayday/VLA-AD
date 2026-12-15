"""Authorized UNBOUND-node resource preflight, not a research training task."""
from pathlib import Path
import argparse,datetime,json,os,random,socket,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'resources/node_intake_v1'

def read_json(p):
    for attempt in range(8):
        try:return json.loads(Path(p).read_text())
        except (OSError,json.JSONDecodeError):
            if attempt==7:raise
            time.sleep(min(3.,.2*2**attempt))

def rank_check(a,folder):
    import torch,torch.distributed as dist
    torch.set_num_threads(1);assert torch.cuda.device_count()==1
    torch.cuda.set_device(0)
    dist.init_process_group('nccl',rank=a.rank,world_size=16,timeout=datetime.timedelta(seconds=120))
    x=torch.full((8,),float(a.rank),device='cuda',dtype=torch.float32)
    dist.all_reduce(x);assert bool(torch.all(x==120.).item())
    m=torch.arange(64,device='cuda',dtype=torch.float32).reshape(8,8)
    value=float((m@m.T).sum().item());assert value==510720.
    free,total=torch.cuda.mem_get_info();assert free>90*(1<<30)
    d=dict(rank=a.rank,device_name=torch.cuda.get_device_name(0),all_reduce=120.,
           matrix_sum=value,free_GiB=free/(1<<30),total_GiB=total/(1<<30),torch=torch.__version__)
    dist.destroy_process_group()
    with (folder/f'rank{a.rank:02d}.json').open('x') as f:json.dump(d,f)

def main(a):
    node=socket.gethostname();auth=read_json(ROOT/'resources/NODE_AUTHORIZATION_V1.json')
    assert node in [x['node'] for x in auth['nodes']]
    assert os.environ.get('COMPUTE_POOL_RUN_DIR'), 'All formal resource checks use the shared queue'
    queue_status=read_json('/mnt/workspace/compute-pool/pools/main/CONTROL.json')['status']
    assert queue_status in ['PAUSED','RUNNING']
    live=read_json(Path('/mnt/workspace/compute-pool/pools/main/nodes')/node/'LIVE.json')
    assert live['instance_id']==node.removesuffix('-master-0')
    folder=OUT/'new_node_preflight'/node/__import__('hashlib').sha256(os.environ['COMPUTE_POOL_RUN_DIR'].encode()).hexdigest()[:16];folder.mkdir(parents=True,exist_ok=True)
    for key in ['TMPDIR','XDG_CACHE_HOME','TORCH_EXTENSIONS_DIR','NUMBA_CACHE_DIR']:
        p=folder/'runtime'/key;p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    if a.rank is not None:return rank_check(a,folder)
    for p in ['/mnt/data/hugsim/scenarios/compatible','/mnt/yehr_workspace/DrivoR','/mnt/workspace/ReCogDrive']:
        assert Path(p).is_dir(),p
    hello=read_json(Path('/mnt/workspace/compute-pool/pools/main/nodes')/node/'HELLO.json')
    assert hello['instance_id']==node.removesuffix('-master-0') and len(hello['devices'])==16
    assert hello['cpu_count']>=160 and hello['memory_gb']>=1500
    assert len(os.sched_getaffinity(0))>=32
    private=folder/'SHARED_WRITE.json';private.write_text(json.dumps(dict(node=node)))
    assert json.loads(private.read_text())['node']==node
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if devices==['']:devices=list(map(str,range(16)))
    assert len(devices)==16
    candidate=random.SystemRandom().randrange(15000,25000)
    with socket.socket() as reserve:reserve.bind(('127.0.0.1',candidate))
    children=[];start=time.monotonic()
    try:
        for rank in range(16):
            log=(folder/f'rank{rank:02d}.log').open('x')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[rank],MASTER_ADDR='127.0.0.1',MASTER_PORT=str(candidate))
            child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'--rank',str(rank)],env=env,stdout=log,stderr=subprocess.STDOUT)
            children.append((child,log))
        while any(p.poll() is None for p,_ in children):
            assert time.monotonic()-start<180,'Resource NCCL preflight deadline'
            assert all(p.poll() in [None,0] for p,_ in children),'Resource preflight rank failed'
            time.sleep(1)
        assert all(p.returncode==0 for p,_ in children)
    finally:
        for p,_ in children:
            if p.poll() is None:p.terminate()
        for p,log in children:p.wait();log.close()
    rows=[json.loads((folder/f'rank{i:02d}.json').read_text()) for i in range(16)]
    result=dict(status='PASS_B19_SIX_NODE_RESOURCE_REAL16',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),node=node,job=node.removesuffix('-master-0'),
        ranks=rows,CPU_affinity=len(os.sched_getaffinity(0)),public_HELLO=hello,
        no_training_or_model_inference=True,queue_status_observed=queue_status,
        executed_via_public_queue_on_authorized_bound_node=True,
        resource_admission_only_on_user_provided_six_nodes=True)
    with (folder/'ACCEPTANCE.json').open('x') as f:json.dump(result,f,indent=2)
    print('B19_NODE_REAL16_PREFLIGHT_PASS',node,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rank',type=int);main(p.parse_args())
