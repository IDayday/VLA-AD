"""Hosted advance expiry review for only the four authorized temporary nodes."""
from pathlib import Path
import datetime,json,time
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'resources/temporary_extra_four_20261108_v1'
if __name__=='__main__':
    d=json.loads((OUT/'FOUR_EXTRA_ADMISSION_ACCEPTANCE_V1.json').read_text());reported=set()
    while len(reported)<4:
        now=datetime.datetime.now(datetime.timezone.utc);ready=[]
        for job,node in d['nodes'].items():
            if job in reported:continue
            expiry=datetime.datetime.fromisoformat(node['expires_at']);remaining=(expiry-now).total_seconds()
            if remaining<=5400:
                ready.append(dict(job=job,node=node['node'],expires_at=node['expires_at'],remaining_minutes=remaining/60));reported.add(job)
        if ready:
            event=dict(event='TEMPORARY_NODE_LEASE_REVIEW_REQUIRED',time=now.isoformat(),nodes=ready,
                action='Review active task ETA/checkpoints; use public node drain when a new long task would outlast the lease',
                no_automatic_task_stop_or_node_release=True)
            path=OUT/('LEASE_REVIEW_'+str(len(reported))+'.json')
            with path.open('x') as f:json.dump(event,f,indent=2)
            print(json.dumps(event),flush=True)
        if len(reported)<4:time.sleep(60)
