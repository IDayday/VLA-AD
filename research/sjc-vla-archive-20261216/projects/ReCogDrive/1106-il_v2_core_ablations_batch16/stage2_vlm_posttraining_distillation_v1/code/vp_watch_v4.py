"""Read-only public snapshot and scientific-stage events, once per minute."""
from vp_common_v2 import *
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import Pool
from poollib.monitor import snapshot
def main():
    prior={x['id']:x['status'] for x in read(ROOT/'resources/public_observer_v3/LIVE.json')['tasks']};early=set();pool=Pool('/mnt/workspace/compute-pool/pools/main')
    while True:
        for attempt in range(8):
            try:state=snapshot(pool,heartbeat_seconds=120);break
            except OSError:
                if attempt==7:raise
                time.sleep(min(3.,.2*2**attempt))
        tasks=[t for t in state['tasks'] if t['group']==GROUP];ignored={'b16_s236_real16_v1','b16_s236_real16_accept_v1'}
        ack=ROOT/'resources/KNOWN_ENGINEERING_FAILURES_V1.json'
        if ack.exists():ignored.update(read(ack)['acknowledged_task_ids'])
        ids={t['id'] for t in tasks}
        active_nodes={n['node'] for n in state['nodes'] if any(t['id'] in ids and t['id'] not in ignored for t in n.get('tasks',[]))}
        alerts=[a for a in state['alerts'] if a['subject'] not in ignored and (a['subject'] in ids or a['subject'] in active_nodes)]
        events=[];current={t['id']:t['status'] for t in tasks}
        for k,v in current.items():
            if k not in ignored and prior.get(k)!=v:events.append(dict(kind='TASK_CHANGE',task=k,status=v))
        if alerts:events.append(dict(kind='ATTENTION',alerts=alerts))
        for p in (ROOT/'runs').glob('*/formal/segment*/LIVE.json'):
            d=read(p);key=str(p)
            if d['seconds']>=300 and key not in early:
                init=read(p.parent/'INITIALIZATION.json');cfg=init['config']
                assert cfg['seed']==SEED and cfg['sampling'] in ['NAT','H50']
                assert d['gradient']>=0 and d['language_gradient']>=0
                assert (p.parent/'rank00_E0.json').exists() or int(p.parent.name[-2:])>0
                snapshot_path=ROOT/'acceptance/early_v3'/(p.parents[2].name+'_'+p.parent.name+'_LIVE.json')
                if not snapshot_path.exists():save(snapshot_path,d)
                proof=dict(status='PASS_REAL_EARLY_VLM_CONTENT_CHECK',source_snapshot=ref(snapshot_path),config=cfg,progress=d)
                output_path=ROOT/'acceptance/early_v3'/(p.parents[2].name+'_'+p.parent.name+'.json')
                if not output_path.exists():save(output_path,proof)
                early.add(key);events.append(dict(kind='EARLY_CONTENT_CHECK_PASS',model=p.parents[2].name,segment=p.parent.name,completed=d['completed'],loss=d['loss']))
        selections=[]
        for p in (ROOT/'selection').glob('*/BEST_TUNE.json'):
            d=read(p)
            if d['status'].startswith('NEEDS_AGENT'):selections.append(dict(experiment=p.parent.name,status=d['status']))
        if selections:events.append(dict(kind='SCIENTIFIC_REVIEW_NEEDED',models=selections))
        save(ROOT/'resources/public_observer_v3/LIVE.json',dict(status='ACTIVE_SCOPED_READ_ONLY_OBSERVER',time=state['time'],pid=os.getpid(),tasks=tasks,alerts=alerts,selections=selections,known_failed_tasks=sorted(ignored)),replace=True)
        if events:
            for event in events:print(json.dumps(dict(time=state['time'],**event),ensure_ascii=False),flush=True)
            p=ROOT/'resources/public_observer_v3/EVENTS.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('a') as f:
                for e in events:f.write(json.dumps(dict(time=state['time'],**e),ensure_ascii=False)+'\n')
        prior=current
        if (ROOT/'acceptance/ALL_18_AND_REPORT_COMPLETE.json').exists():return
        time.sleep(60)
if __name__=='__main__':main()
