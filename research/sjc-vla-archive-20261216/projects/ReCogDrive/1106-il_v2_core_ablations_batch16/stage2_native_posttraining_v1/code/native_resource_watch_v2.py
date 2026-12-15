"""Cached public facility alerts/allocation gaps; no additional pool/cloud scan."""
from native_common_v1 import *
def main():
    source=B16/'stage2_paper_supplement_v1/resources/shared_public_observer_v2/LIVE.json';known=set();idle={};reported=set();counts={}
    while not (ROOT/'acceptance/SIX_GROUPS_FINAL_ACCEPTANCE_V1.json').exists():
        d=read(source);now=time.time();age=now-datetime.datetime.fromisoformat(d['time']).timestamp()
        alerts=list(d.get('alerts',[]))
        if age>180:alerts.append(dict(code='PUBLIC_OBSERVER_CACHE_STALE',age_seconds=age))
        keys={json.dumps(a,sort_keys=True) for a in alerts}
        for a in alerts:
            if json.dumps(a,sort_keys=True) not in known:print(json.dumps(dict(event='NATIVE_PUBLIC_FACILITY_ALERT',**a)),flush=True)
        known=keys;nodes=[];pending=[t for t in d['tasks'] if t['group']=='b16_native_posttraining_v1' and t['status']=='QUEUED']
        ready_cpu=len(pending);ready_gpu=[]
        for task in pending:
            ident=task['id']
            if ident not in counts:counts[ident]=read(Path('/mnt/workspace/compute-pool/pools/main/tasks')/(ident+'.json'))['resources']['gpus']
            if counts[ident]>0:ready_gpu.append(task)
        ready_cpu-=len(ready_gpu);pending=ready_gpu
        for node in d['nodes']:
            gpu=0
            for ident in node['tasks']:
                if ident not in counts:counts[ident]=read(Path('/mnt/workspace/compute-pool/pools/main/tasks')/(ident+'.json'))['resources']['gpus']
                gpu+=counts[ident]
            nodes.append(dict(node=node['node'],reserved_GPUs=gpu,tasks=node['tasks'],status=node['status']))
            if gpu==0 and pending and node['status'] in ['COMPUTING','READY_IDLE']:
                idle.setdefault(node['node'],now)
                if now-idle[node['node']]>300 and node['node'] not in reported:
                    print(json.dumps(dict(event='NATIVE_GPU_ALLOCATION_GAP_REVIEW',node=node['node'],seconds=now-idle[node['node']],ready_GPU_tasks=len(pending),queued_CPU_tasks=ready_cpu,not_actual_utilization=True)),flush=True);reported.add(node['node'])
            else:idle.pop(node['node'],None);reported.discard(node['node'])
        save(ROOT/'resources/RESOURCE_WATCH_LIVE_V2.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),public_snapshot=d['time'],pid=os.getpid(),nodes=nodes,ready_GPU_tasks=len(pending),ready_CPU_tasks=ready_cpu,CPU_only_queued_work_does_not_trigger_false_GPU_gap=True),replace=True)
        time.sleep(60)
if __name__=='__main__':main()
