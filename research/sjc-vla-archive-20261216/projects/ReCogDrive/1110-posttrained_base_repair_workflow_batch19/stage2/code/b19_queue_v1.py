"""Only immutable b19_s2 public tasks, lower priority than the active batch16 course."""
from b19_common import *
import subprocess

def submit(ident,script,args,gpus=0,cpus=8,mem=16,priority=190,after=(),requirements=()):
    assert ident.startswith('b19_s2_')
    existing=Path('/mnt/workspace/compute-pool/pools/main/tasks')/(ident+'.json')
    if existing.exists():return ident
    script=Path(script).resolve();assert script.is_relative_to(ROOT)
    cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group','b19_stage2_v1',
        '--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),'--priority',str(priority),'--cwd',str(ROOT),
        '--stall-seconds','2400','--env','PYTHONDONTWRITEBYTECODE=1']
    for folder in [ROOT/'code',ROOT/'frozen/protocol_v1',ROOT/'frozen/workflow_v1',ROOT/'frozen/vlm_v1']:
        for p in sorted(folder.glob('*.py')):cmd+=['--code',str(p)]
    for p in [VLM_SOURCE/'code/vlm_core.py']:
        if p.exists():cmd+=['--code',str(p)]
    for dep in after:cmd+=['--after',dep]
    for p,status in requirements:cmd+=['--require-status',str(p)+'='+status]
    cmd+=['--','{python}','-u','-B',str(script),*map(str,args)]
    result=subprocess.run(cmd,text=True,capture_output=True)
    if result.returncode:raise RuntimeError((ident,result.stdout[-1500:],result.stderr[-1500:]))
    save(ROOT/'resources/submissions'/(ident+'.json'),dict(id=ident,script=ref(script),arguments=list(map(str,args)),
        gpus=gpus,cpus=cpus,memory_GiB=mem,priority=priority,after=list(after),requirements=[list(map(str,x)) for x in requirements],time=stamp()))
    return ident
