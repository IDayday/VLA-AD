"""One task-local public snapshot per minute for this batch's independent scopes.

This imports the public read-only monitor; no queue, worker, binding or task
definition is mutated. Exact acknowledged IDs remain visible in the config.
"""
from pathlib import Path
import datetime,errno,json,os,sys,time
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import Pool
from poollib.monitor import snapshot
ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'resources/SHARED_PUBLIC_OBSERVER_SCOPES_V1.json'
OUT=ROOT/'resources/shared_public_observer_v1'

def read(path):
    for attempt in range(8):
        try:return json.loads(Path(path).read_text())
        except OSError as e:
            if e.errno!=errno.ESTALE or attempt==7:raise
            time.sleep(min(15,2**attempt))

def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n');os.replace(temp,path)

if __name__=='__main__':
    pool=Pool('/mnt/workspace/compute-pool/pools/main');prior=None;known_alerts=set();complete=set()
    while True:
        cfg=read(CONFIG);began=time.monotonic()
        for attempt in range(8):
            try:state=snapshot(pool,heartbeat_seconds=cfg.get('heartbeat_seconds',120));break
            except OSError as error:
                if error.errno!=errno.ESTALE or attempt==7:raise
                time.sleep(min(15,2**attempt))
        elapsed=time.monotonic()-began;groups={g['name']:g for g in cfg['groups']};tasks={}
        ignored=set()
        for group in groups.values():
            ignored.update(group.get('acknowledged_task_ids',[]))
            for p in group.get('acknowledgement_files',[]):ignored.update(read(p)['acknowledged_task_ids'])
        for task in state['tasks']:
            if task['group'] in groups and task['id'] not in ignored:tasks[task['id']]=task
        alerts=[a for a in state['alerts'] if a['subject'] in tasks or a['subject'] in cfg['owned_nodes']]
        keys={json.dumps(a,sort_keys=True) for a in alerts};new_alerts=[a for a in alerts if json.dumps(a,sort_keys=True) not in known_alerts]
        known_alerts=keys;events=[]
        if new_alerts:events.append(dict(event='ATTENTION_REQUIRED',alerts=new_alerts))
        now={k:r['status'] for k,r in tasks.items()}
        if prior is not None:
            changes=[dict(id=k,group=tasks[k]['group'],before=prior.get(k),status=v)
                for k,v in now.items() if prior.get(k)!=v and v in ['RUNNING','COMPLETE','FAILED','INVALID']]
            if changes:events.append(dict(event='TASK_STATE_CHANGES',changes=changes))
        for name in groups:
            rows=[t for t in tasks.values() if t['group']==name]
            if rows and all(r['status']=='COMPLETE' for r in rows) and name not in complete:
                complete.add(name);events.append(dict(event='GROUP_COMPLETE',group=name,tasks=len(rows)))
        nodes=[dict(node=n['node'],status=n['status'],tasks=[t['id'] for t in n.get('tasks',[])])
            for n in state['nodes'] if n['node'] in cfg['owned_nodes']]
        output=dict(status='ACTIVE_SHARED_READ_ONLY_PUBLIC_OBSERVER',time=state['time'],pid=os.getpid(),
            sample_seconds=elapsed,groups=list(groups),nodes=nodes,alerts=alerts,
            tasks=[{k:t[k] for k in ['id','group','status','progress','reasons'] if k in t} for t in tasks.values()],
            acknowledged_task_ids=sorted(ignored),one_public_snapshot_for_all_groups=True)
        write(OUT/'LIVE.json',output)
        if prior is None:
            print(json.dumps(dict(event='SHARED_PUBLIC_OBSERVER_READY',time=state['time'],groups=len(groups),
                current_tasks=len(tasks),nodes=nodes,alerts=alerts,sample_seconds=elapsed),ensure_ascii=False),flush=True)
        for event in events:
            print(json.dumps(dict(event,time=state['time']),ensure_ascii=False),flush=True)
        if events:
            with (OUT/'EVENTS.jsonl').open('a') as f:
                for event in events:f.write(json.dumps(dict(event,time=state['time']),ensure_ascii=False)+'\n')
        prior=now;time.sleep(cfg.get('poll_seconds',60))
