"""Continue frozen selection, full paired scoring and 16-device admission from queue receipts."""
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time
from checkpoint import TASK, read, save, digest

NAME='v008-original-residual'
ROOT=TASK/'records'/NAME
POOL=TASK.parents[1]/'compute-pool/pools/main'
LIVE=TASK/'work/v008-live.json'

def run(file):
    subprocess.run([sys.executable,'-B',TASK/'code'/file],check=True)

def check_jobs(directory):
    jobs={}
    for f in sorted(directory.glob('edge85-*-r2-*.json')):
        result=POOL/'results'/f.name
        if result.exists():state=read(result)['status']
        elif (POOL/'invalid'/f.name).exists():state='INVALID'
        elif (POOL/'claims'/f.stem/'STARTED.json').exists():state='running'
        else:state='waiting'
        jobs[f.stem]=state
    broken={k:v for k,v in jobs.items() if v not in ('waiting','running','COMPLETE')}
    if broken:raise RuntimeError(str(broken))
    return jobs

def release_direct():
    evidence=ROOT/'direct/dsw-measured.json'
    target=ROOT/'direct/dsw-parity.json'
    if read(target)['status']!='accepted':
        save(target,dict(read(evidence),evidence_sha256=digest(evidence),released_utc=datetime.now(timezone.utc).isoformat()))

def loop():
    while True:
        full=ROOT/'fulltest'
        for stage in ('confirm768','fulltest'):
            directory=ROOT/stage
            if directory.exists():
                state=check_jobs(directory)
                if state:
                    step=stage
                    jobs=state
        save(LIVE,dict(time=datetime.now(timezone.utc).isoformat(),stage=step,jobs=jobs))
        if all((ROOT/'confirm768'/f'v{v}.json').exists() for v in (1,2)) and not (full/'edge85-v008-original-residual-fulltest-r2-final-v2.json').exists():
            run('publish_report.py')
            try:run('select_v008.py')
            except subprocess.CalledProcessError:
                release_direct()
                raise
        if all((full/f'v{v}.json').exists() for v in (1,2)):
            if not (full/'comparison.json').exists():
                run('full_comparison.py')
                run('publish_report.py')
            release_direct()
            jid='edge85-v008-three-seed-direct16-r2'
            result=POOL/'results'/(jid+'.json')
            if result.exists():
                if read(result)['status']!='COMPLETE':raise RuntimeError('16-card direct check failure')
                p=read(ROOT/'direct/dlc-parity.json')
                assert p['status']=='accepted' and p['cases']==32 and len(p['devices'])==16 and len(p['seeds'])==3
                run('publish_report.py')
                return
        time.sleep(30)

if __name__=='__main__':
    try:loop()
    except Exception as exc:
        root=read(LIVE) if LIVE.exists() else {}
        save(LIVE,dict(root,error=repr(exc)))
        raise
