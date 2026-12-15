"""Recover committed job receipts if a shared-filesystem read or marker write was interrupted."""
import time,os,sys
from pathlib import Path
from state import DATA,read,write,enqueue,exclusive,retry_io

def reconcile():
    state=read(DATA/'ledger-state.json'); now=time.time()
    all_jobs=0; missing=[]; repaired=[]; retries=[]; errors=[]
    for directory in (DATA/'jobs').iterdir():
        if not directory.is_dir():continue
        for request in directory.glob('*/request.json'):
            all_jobs+=1;p=request.parent;k=f'{directory.name}/{p.name}'
            decision=p/'decision.json'
            if k in state['runs']:continue
            if decision.exists():
                if now-decision.stat().st_mtime<70:continue
                if all((p/name).exists() for name in ('inference.json','scoring.json')):missing.append(str(p))
                continue
            if now-request.stat().st_mtime<80:continue
            err=p/'error.json'
            if err.exists():
                msg=read(err)['error']
                if any(e in msg for e in ('Stale file handle','Input/output error','Connection timed out')) and len(list(p.glob('retry-*.json')))<4:
                    err.rename(p/f'retry-{time.time_ns()}.json');retries.append(k)
                else:errors.append(k);continue
            stamp=request.stat().st_mtime_ns
            name=f'{stamp:022d}-{directory.name}-{p.name}.json'
            if not any((DATA/q/name).exists() for q in ('incoming','rotation-hold')):
                enqueue(p);repaired.append(k)
    if missing:
        with (DATA/'service.log').open('a') as stream:
            stream.write(''.join(f'{p}\n' for p in missing))
    write(DATA/'queue-check.json',dict(requests=all_jobs,missing_log_entries_restored=missing,repaired_markers=repaired,retried_transient_errors=retries,errors=errors))
if __name__=='__main__':
    with exclusive(DATA/'reconcile.lock',wait=True):
        while not (DATA/'end-reconcile').exists():
            retry_io(reconcile)
            if '--watch' not in sys.argv:break
            time.sleep(220)
