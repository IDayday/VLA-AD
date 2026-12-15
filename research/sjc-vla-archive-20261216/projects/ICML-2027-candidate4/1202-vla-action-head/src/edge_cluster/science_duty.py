"""Report cloud-duty minutes aligned across assigned jobs and accounted to genuine scientific work."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import mean
import sys
from node import JOBS, TASK
sys.path.insert(0,str(TASK.parents[1]/'dlc-gpu-report'))
from gpu_report.client import Client
from gpu_report.collect import fetch_metric


def read(path): return json.loads(path.read_bytes())

def main():
    now=datetime.now(timezone.utc); end=60*math.floor(now.timestamp()/60)
    root=TASK/'records/edge-cluster'/('duty-'+now.strftime('%Y%m%dT%H%M%SZ'));(root/'metrics').mkdir(parents=True)
    pool=TASK.parents[1]/'compute-pool/pools/main'; intervals={node:[] for node in JOBS}
    groups = {node: set() for node in JOBS}
    for spec in (pool/'tasks').glob('c4*.json'):
        task=spec.stem; start=pool/'claims'/task/'STARTED.json'; result=pool/'results'/spec.name
        if not spec.is_file() or not start.is_file(): continue
        s,c=read(spec),read(start)
        if (s['group'].endswith('-admission')
                or Path(s['cwd'].replace('{workspace}', str(TASK.parents[1]))).resolve() != TASK
                or len(c['allocation']['devices'])!=16 or any(x in task for x in ('probe-dlc','window-end','-window-v'))): continue
        node=c['owner']['instance_id']; t1=datetime.fromisoformat(c['time']).timestamp()
        if node in intervals:
            groups[node].add(s['group'])
            t2=datetime.fromisoformat(read(result)['time']).timestamp() if result.is_file() else now.timestamp()
            intervals[node].append((task,t1,t2))
    def stats(expected,data):
        values=[data[t] for t in sorted(expected) if t in data]
        return {'minutes_requested':len(expected),'minutes_with_cloud_value':len(values),'average_percent':mean(values) if values else None}
    result={}
    client=Client('cn-wulanchabu')
    for node,runs in intervals.items():
        science={t for _,a,b in runs for t in range(60*math.ceil(a/60),60*math.floor(b/60),60)}
        job=client.request('pai-dlc','GetJob',job_id=node)
        if job['JobId']!=node: raise ValueError('Cloud metric identity mismatch')
        metrics=fetch_metric(client,{'job':job,'segments':[{'start':min(science|{end-900}),'end':end}]},root,'cn-wulanchabu')
        result[node]={k:stats(v,metrics) for k,v in {'same_last_5min':range(end-300,end,60),'same_last_15min':range(end-900,end,60),'scientific_full_minutes':science}.items()}
        result[node]['included_task_groups'] = sorted(groups[node])
        result[node]['tasks']={name:stats(range(60*math.ceil(a/60),60*math.floor(b/60),60),metrics) for name,a,b in runs}
    doc={'utc':now.isoformat(),'source':'JOB_GPU_ACCELERATOR_DUTY_UTIL','scope':'All candidate4 c4* claims in the exact project task directory requesting 16 actual devices on the two authorized jobs, independent of their group names. Admission, node-window maintenance and hardware probes excluded. Whole claimed minutes include scientific preparation and ending tails; the pool stops its idle filler before GPU claims. Overlapping minutes are deduplicated. Recent windows refer to all cloud samples at common clock times and may include idle periods. Cloud reporting lag retained.', 'nodes':result}
    (root/'summary.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(root,[(n,{k:v for k,v in d.items() if k not in ('tasks','included_task_groups')}) for n,d in result.items()])

if __name__=='__main__': main()
