"""Submit to the previously verified DLC binding, and archive its immutable task receipt."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
POOL=Path('/mnt/workspace/compute-pool')
JOB='dlcapsaa397jh5ti'

def submit(name,gpus,cpus,memory,priority,command,code=(),after=(),status=(),group='c3-1202'):
    node=JOB+'-master-0'
    marker=json.loads((ROOT/'evidence/node-marker.json').read_bytes())
    binding=json.loads((POOL/'pools/main/bindings'/f'{node}.json').read_bytes())
    if (binding['instance_id'],binding['status'],marker['hostname'],marker['status'])!=(JOB,'BOUND',node,'PASS'):
        raise ValueError('Authorized node binding does not match')
    cmd=[str(POOL/'bin/pool'),'submit','--id',name,'--group',group,'--gpus',str(gpus),'--cpus',str(cpus),
         '--mem-gb',str(memory),'--priority',str(priority),'--label','mode=production','--require-path',marker['marker']]
    for item in code:cmd+=['--code',str((ROOT/item).resolve())]
    for item in after:cmd+=['--after',item]
    for item in status:cmd+=['--require-status',str(ROOT/item)+'=PASS']
    cmd+=['--','/bin/bash',str(ROOT/'src/on_node.sh'),*map(str,command)]
    result=subprocess.run(cmd,check=True,capture_output=True,text=True)
    receipt=json.loads(result.stdout)
    if receipt['id']!=name or receipt['required_paths']!=[marker['marker']]:
        raise RuntimeError('Submission readback differs')
    (ROOT/'evidence'/f'{name}-submission.json').write_text(result.stdout)
    return name

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--gpus',type=int,required=True)
    p.add_argument('--cpus',type=int,required=True);p.add_argument('--mem',type=int,required=True);p.add_argument('--priority',type=int,default=8)
    for k in ['code','after','status']:p.add_argument('--'+k,action='append',default=[])
    p.add_argument('cmd',nargs=argparse.REMAINDER)
    a=p.parse_args(); print(submit(a.name,a.gpus,a.cpus,a.mem,a.priority,a.cmd[1:] if a.cmd[0]=='--' else a.cmd,a.code,a.after,a.status))
