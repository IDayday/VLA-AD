"""Short, bounded verification jobs in the existing main queue."""
from pathlib import Path
import os,sys,json,time,socket,subprocess,shutil
ROOT=Path(__file__).resolve().parents[1]
facility=ROOT.parents[1]/'compute-pool'
sys.path.insert(0,str(facility))
from poollib.common import Pool,read,atomic,age
from poollib.queue import submit,verify_code
from poollib.monitor import progress
pool=Pool(facility/'pools/main');P=pool.path
ALLOW={'dlc1kgae4r1bi2iq','dlc1tbxednwlxv82','dlcvy04jvbvkwf4k','dlcw7ybd7pcjmbu1'}
marker='/dev/shm/edge1214-drivor-b2-navtest-admitted'
def live(n):
    node=n+'-master-0'
    h=read(P/'nodes'/node/'HELLO.json');l=read(P/'nodes'/node/'LIVE.json')
    b=read(P/f'bindings/{node}.json')
    assert n in ALLOW and l['instance_id']==b['instance_id']==h['instance_id']==n
    assert l['status'] in ('READY_IDLE','COMPUTING') and age(l['time'])<100
    assert b['status']=='BOUND' and b['fingerprint']==h['fingerprint'] and len(h['devices'])==16
    assert set(h['gpu_names'])=={'PPU-ZW810E'} and h['cpu_count']>=161 and h['memory_gb']>=1025
    return dict(node=node,session=l['session'],status=l['status'],fingerprint=h['fingerprint'])
def schedule(job,config):
    approved=read(ROOT.parents[1]/'Alpamayo/1214-batch2-edge-navsim-drivor/records/admission.json')
    assert {k+'-master-0' for k in ALLOW}==set(approved['navtest_allowed_nodes']) and approved['navtest_placement_marker']==marker
    assert read(P/'CONTROL.json')['status']=='RUNNING'
    nodes=[]
    for n in sorted(ALLOW):
        try:nodes.append(live(n))
        except (OSError,AssertionError):pass
    if not nodes:raise RuntimeError('no current approved 16-card node')
    print(nodes,flush=True)
    spec=read(config); stage=ROOT/'checks'/job
    assert not stage.exists() and not (P/'tasks'/f'{job}.json').exists()
    assert sorted(i for s in spec for i in s['cards'])==list(range(16))
    assert sum(len((ROOT/'manifests'/s['manifest']).read_text().split())*len(s['lanes'].split(',')) for s in spec)<=128
    stage.mkdir();shutil.copytree(ROOT/'tuning/candidate/code',stage/'code')
    shutil.copyfile(config,stage/'panels.json')
    for s in spec:shutil.copyfile(ROOT/'manifests'/s['manifest'],stage/s['manifest'])
    entries={p.stem for p in (P/'tasks').glob('*.json')}
    for k in ('results','invalid','claims'):entries-={p.stem for p in (P/k).iterdir()}
    priority=min([-1500]+[read(P/'tasks'/f'{k}.json')['priority']-1 for k in entries])
    files=[str(f) for f in stage.rglob('*') if f.is_file()]
    submit(pool,['/usr/local/bin/python3','-Bu',str(Path(__file__).resolve()),'run',job],
           cpus=160,memory_gb=1024,gpus=16,ident=job,group=job,priority=priority,cwd=str(ROOT),
           labels={'mode':'production'},required_paths=[marker,'/mnt/data/WorldEngine/bin/we',str(ROOT.parents[1]/'Alpamayo/1214-ga-full-navtrain/records/ga2-ec-selected.json')],
           code_files=files,exclusive=True,allow_idle_fill=False,stall_seconds=900,timeout_seconds=1800)
    spec=read(P/'tasks'/f'{job}.json');verify_code(pool,spec)
    atomic(ROOT/'checks'/f'{job}-submitted.json',dict(job=job,nodes=nodes,priority=priority))
    print('submitted',job,priority)
def execute(job):
    node=socket.gethostname()
    assert os.environ['COMPUTE_POOL_TASK']==job and os.environ['COMPUTE_POOL_NODE']==node
    assert os.access(marker,os.R_OK)
    identity=live(node.removesuffix('-master-0'));owner=read(P/'claims'/job/'OWNER.json')
    assert owner['session']==identity['session'] and owner['instance_id'] in ALLOW
    assert len(set(os.environ['CUDA_VISIBLE_DEVICES'].split(',')))==16
    assert len(os.sched_getaffinity(0))==160
    target=ROOT/'runs'/job;target.mkdir()
    atomic(target/'node.json',identity)
    stage=ROOT/'checks'/job;code=stage/'code'
    panels=read(stage/'panels.json')
    tasks=[];total=0
    for s in panels:
        manifest=stage/s['manifest']
        total+=len(manifest.read_text().split())*len(s['lanes'].split(','))
        command=[code/'env',code/'node.py',s['mode'],manifest,target/s['name'],'--model',s['model'],'--lanes',s['lanes'],'--replicas',str(s.get('replicas',1)),
                 '--cpu',str(s.get('cpu',2*len(s['cards']))),'--devices',','.join(map(str,s['cards']))]
        command.extend(['--renderers',str(s.get('renderers',1))])
        if s['mode']=='mine':command.extend(['--threshold',str(s.get('threshold',.8)),'--version',str(s.get('version',2))])
        with (target/(s['name']+'.log')).open('wb') as f:
            tasks.append(subprocess.Popen(command,stdout=f,stderr=f))
    n=0
    while any(t.poll() is None for t in tasks):
        n=max(n,len(list(target.glob('*/*/*/accepted.json'))))
        progress(n,total,job)
        print(n,total,[t.poll() for t in tasks],flush=True)
        # Re-check immediately at process exit, no fixed 12 s shutdown lag.
        try:next(t for t in tasks if t.poll() is None).wait(timeout=10)
        except (StopIteration,subprocess.TimeoutExpired):pass
    assert all(t.returncode==0 for t in tasks)
    assert len(list(target.glob('*/*/*/accepted.json')))==total
    progress(total,total,job)
if __name__=='__main__':
    if sys.argv[1]=='run':execute(sys.argv[2])
    else:schedule(sys.argv[2],Path(sys.argv[3]))
