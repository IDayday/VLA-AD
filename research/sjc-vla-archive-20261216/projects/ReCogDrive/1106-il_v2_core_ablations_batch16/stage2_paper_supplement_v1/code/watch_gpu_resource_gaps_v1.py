"""Alert on sustained unallocated GPUs using the existing public snapshot cache.

No extra global snapshots, no dispatch, no queue or node mutations. Allocation
is not GPU utilization. CPU-only work can coexist with unallocated GPUs.
"""
from comprehensive_data_v1 import ROOT,read
from pathlib import Path
import datetime,json,os,time

SOURCE=ROOT/'resources/shared_public_observer_v2/LIVE.json'
OUT=ROOT/'resources/gpu_resource_gaps_v1'
TASKS=Path('/mnt/workspace/compute-pool/pools/main/tasks')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    counts={};idle={};reported=set();first=True
    while not (ROOT/'resources/COMPREHENSIVE_DELIVERY_ACCEPTANCE_V1.json').exists():
        state=read(SOURCE);now=time.time()
        assert now-datetime.datetime.fromisoformat(state['time']).timestamp()<240,'Public observer cache stale'
        pending=[t for t in state['tasks'] if t['status']!='COMPLETE']
        events=[];rows=[]
        for node in state['nodes']:
            active=[]
            for name in node['tasks']:
                if name not in counts:counts[name]=read(TASKS/(name+'.json'))['resources']['gpus']
                active.append(dict(task=name,reserved_GPUs=counts[name]))
            reserved=sum(t['reserved_GPUs'] for t in active)
            row=dict(node=node['node'],status=node['status'],reserved_GPUs=reserved,tasks=active)
            rows.append(row);key=node['node']
            if node['status'] in ['COMPUTING','READY_IDLE','IDLE'] and reserved==0 and pending:
                idle.setdefault(key,now)
                if now-idle[key]>=300 and key not in reported:
                    ready=[t for t in pending if t['status']=='QUEUED']
                    events.append(dict(event='GPU_RESOURCE_GAP_REQUIRES_REVIEW',node=key,
                        unallocated_seconds=now-idle[key],current_tasks=active,
                        queued_tasks=len(ready),remaining_tasks=len(pending),
                        not_a_GPU_utilization_measurement=True))
                    reported.add(key)
            else:
                if key in reported:events.append(dict(event='GPU_ALLOCATION_RESUMED',node=key,reserved_GPUs=reserved,status=node['status']))
                idle.pop(key,None);reported.discard(key)
        stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
        if first:
            print(json.dumps(dict(event='GPU_RESOURCE_GAP_OBSERVER_READY',nodes=rows,
                source_time=state['time'],reads_existing_public_snapshot_only=True)),flush=True);first=False
        data=dict(status='ACTIVE_RESOURCE_ALLOCATION_OBSERVER',time=stamp,source_time=state['time'],
            nodes=rows,not_a_GPU_utilization_measurement=True)
        tmp=OUT/'LIVE.tmp';tmp.write_text(json.dumps(data)+'\n');os.replace(tmp,OUT/'LIVE.json')
        for event in events:
            event['time']=stamp
            with (OUT/'EVENTS.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            print(json.dumps(event),flush=True)
        time.sleep(60)
    print('COMPREHENSIVE_DELIVERY_ACCEPTED_RESOURCE_OBSERVER_COMPLETE',flush=True)

if __name__=='__main__':main()
