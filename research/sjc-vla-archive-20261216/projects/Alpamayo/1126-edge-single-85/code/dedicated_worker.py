"""Run the public worker with a per-process filter for this project's authorized queue entries."""
import os
from pathlib import Path
import socket
import sys
task=Path(__file__).resolve().parents[1];facility=task.parents[1]/'compute-pool'
sys.path.insert(0,str(facility))
from poollib import worker
from poollib.cli import main
from poollib.common import read
from poollib.queue import unmet,validate,order,free_resources,allocation as original_allocation
def projects(pool,node):
    result=[]
    for f in (pool.path/'tasks').glob('edge85-*.json'):
        if (pool.path/'results'/f.name).exists() or (pool.path/'claims'/f.stem).exists() or (pool.path/'invalid'/f.name).exists():continue
        job=read(f)
        if job['id']!=f.stem or not (job['group']=='edge85' or job['group'].startswith('edge85-')):continue
        validate(job)
        if not unmet(pool,job,node):result.append(job)
    return sorted(result,key=order)
def dedicated_allocation(task,node,running,ready):
    r=task['resources']
    if r['gpus']:
        return original_allocation(task,node,running,ready)
    if any(a['exclusive'] for a in running) or (task['exclusive'] and running):
        return None
    cpu_jobs=[a for a in running if not a['devices']]
    if len(cpu_jobs)>=4:return None
    free,memory,_=free_resources(node,running)
    if len(free)<r['cpus'] or memory<r['memory_gb']:return None
    # After the current GPU allocation completes, equal/higher priority GPU work must still fit.
    future_free,future_memory,_=free_resources(node,cpu_jobs)
    for other in ready:
        gpu=other['resources']
        if gpu['gpus'] and other['priority']<=task['priority']:
            if len(future_free)-r['cpus']<gpu['cpus'] or future_memory-r['memory_gb']<gpu['memory_gb']:return None
    return dict(task=task['id'],cpu_ids=free[:r['cpus']],devices=[],memory_gb=r['memory_gb'],exclusive=task['exclusive'])
if __name__=='__main__':
    name=socket.gethostname()
    if name not in ('dlc15cu3grkqd5xb-master-0','dlczj2mff063pi2o-master-0'):raise RuntimeError('Unassigned node')
    worker.candidates=projects
    worker.allocation=dedicated_allocation
    sys.argv=['pool.py','--pool',str(facility/'pools/main'),'worker','--python','/usr/local/bin/python3','--label','mode=production','--poll-seconds','3','--heartbeat-seconds','8']
    main()
