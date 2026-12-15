"""Read-only natural drain watch after user paused future queue admissions."""
from pathlib import Path
import datetime,hashlib,json,os,sys,time
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import Pool
from poollib.monitor import snapshot
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'resources/node_replacement_20261108_v1'
QUEUE=Path('/mnt/workspace/compute-pool/pools/main')

def read(p):
    for i in range(8):
        try:return json.loads(Path(p).read_text())
        except (OSError,json.JSONDecodeError):
            if i==7:raise
            time.sleep(min(3,.2*2**i))

def save(path,d):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');os.replace(tmp,path)

def main():
    manifest=OUT/'QUEUE_PRESERVATION_V1.json'
    while not manifest.exists():time.sleep(5)
    preserved=read(manifest);allowed=set(preserved['allowed_nodes']);pool=Pool(str(QUEUE))
    previous=None;stable=0
    while True:
        assert read(QUEUE/'CONTROL.json')['status']=='PAUSED','Queue admission must remain paused'
        d=snapshot(pool);nodes=[n for n in d['nodes'] if n['node'] in allowed]
        assert len(nodes)==6
        jobs=[dict(node=n['node'],task=t['id'],state=t['state']) for n in nodes for t in n.get('tasks',[])]
        live=dict(time=d['time'],status='DRAINING_USER_RESOURCE_REPLACEMENT',
            remaining_inflight=jobs,node_states={n['node']:n['status'] for n in nodes},
            queue_control='PAUSED',tasks_not_cancelled=True)
        save(OUT/'LIVE.json',live)
        signature=tuple(sorted(x['task'] for x in jobs))
        if signature!=previous:
            print(json.dumps(dict(event='INFLIGHT_DRAIN_CHANGED',**live)),flush=True);previous=signature
        unresolved=[n for n in nodes if n.get('unresolved')]
        ready=not jobs and not unresolved and all(n['status'] in ['DRAINED','READY_IDLE'] for n in nodes)
        stable=stable+1 if ready else 0
        if stable>=2:
            changed=[]
            for path,digest in preserved['task_files'].items():
                p=Path(path)
                if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:changed.append(path)
            assert not changed,changed
            result=dict(status='PASS_ALL_SIX_NODES_NATURALLY_DRAINED_QUEUE_PRESERVED',
                time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                nodes=nodes,queue_task_files_unchanged=len(preserved['task_files']),
                queue_control_still_PAUSED=True,no_inflight_or_unresolved_claims=True,
                two_observations_one_minute_apart=True,
                physical_GPU_process_and_output_review_still_required=True,
                no_cloud_nodes_released=True,no_workers_restarted=True)
            save(OUT/'NATURAL_DRAIN_ACCEPTANCE_V1.json',result)
            print('ALL_SIX_NODES_DRAINED_READY_FOR_FINAL_OUTPUT_AND_GPU_REVIEW',flush=True);return
        time.sleep(60)

if __name__=='__main__':main()
