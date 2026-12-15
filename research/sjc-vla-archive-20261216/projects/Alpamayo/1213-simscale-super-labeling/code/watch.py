"""Read only this job's public claim, heartbeat and result; no global queue scans."""
from base import *
import time, sys, datetime
job=sys.argv[1] if len(sys.argv)>1 else 'alp1213-simscale-super-pilot-v1'
p=ROOT.parents[1]/'compute-pool/pools/main'
def get(f):
    for k in range(5):
        try:return read(f)
        except FileNotFoundError:return {}
        except OSError:
            if k==4:raise
            time.sleep(.3)
def age(stamp):
    return time.time()-datetime.datetime.fromisoformat(stamp).timestamp()
while True:
    claim=p/'claims'/job
    res=get(p/'results'/(job+'.json'))
    bad=get(p/'invalid'/(job+'.json'))
    node=get(claim/'OWNER.json').get('node')
    live=get(p/'nodes'/str(node)/'LIVE.json')
    state=get(claim/'PROGRESS.json')
    run=get(REC/'live.json')
    status=res.get('status') or ('INVALID' if bad else 'RUNNING' if node else 'QUEUED')
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    row=dict(utc=stamp,status=status,node=node,task=job,heartbeat=live.get('time'),progress=state,run=run)
    with (REC/'watch.jsonl').open('a') as f:print(json.dumps(row),file=f)
    print(stamp,status,node,state.get('completed'),run.get('failed'),run.get('parity'),flush=True)
    if res or bad:
        dump(REC/'pool-result.json',res or bad)
        sys.exit(0 if status=='COMPLETE' else 2)
    if live and age(live['time'])>180 or state and age(state['advanced_at'])>1800: sys.exit(2)
    time.sleep(30)
