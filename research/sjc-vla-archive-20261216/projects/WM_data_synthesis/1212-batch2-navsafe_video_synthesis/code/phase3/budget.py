"""Offline manifest accounting. Only a recorded request reserves a render attempt."""
import argparse,fcntl
from common import *
LIMIT={'regular':4200,'reserve':800,'exceptional':500}

def register(run_id,bucket,items,why):
    if bucket not in LIMIT or not items or not why.strip():raise ValueError('Missing render purpose or items')
    if bucket=='exceptional' and len(why)<35:raise ValueError('Document the gap and evidence for additional value')
    if len({r['sample_id'] for r in items})!=len(items):raise ValueError('Duplicate sample in a render attempt')
    path=REC/'video-budget.json'
    entry=dict(id=run_id,bucket=bucket,samples=len(items),cameras=sum(len(r['cameras']) for r in items),
               ids=[r['sample_id'] for r in items],why=why)
    with (ROOT/'.budget.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ledger=read(path)['reservations'] if path.exists() else []
        existing=next((r for r in ledger if r['id']==run_id),None)
        if existing and existing!=entry:raise ValueError('Reservation id already used for a different scope')
        if not existing:ledger.append(entry)
        totals={k:sum(x['samples'] for x in ledger if x['bucket']==k) for k in LIMIT}
        if any(totals[k]>LIMIT[k] for k in LIMIT):raise ValueError('Render budget exceeded')
        save_json(path,dict(stage=3,limits=LIMIT,reserved=totals,cameras=sum(r['cameras'] for r in ledger),
            remaining={k:LIMIT[k]-totals[k] for k in LIMIT},reservations=ledger))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run_id');p.add_argument('bucket',choices=list(LIMIT));p.add_argument('reason')
    p.add_argument('manifests',type=Path,nargs='+')
    a=p.parse_args()
    register(a.run_id,a.bucket,[r for f in a.manifests for r in lines(f)],a.reason)
