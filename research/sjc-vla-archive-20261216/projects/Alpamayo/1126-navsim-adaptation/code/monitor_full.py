"""Watch the exact full-split queue jobs and scientific receipts until both versions accept."""
import sys,time,subprocess
from cohorts import TASK
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
from contract import read,write
pool=TASK.parents[1]/'compute-pool/pools/main'
root=TASK/'work/full'
while True:
    status={}
    for job in sorted(root.glob('navadapt1126-*.json')):
        tid=job.stem
        state=pool/'results'/(tid+'.json')
        run=pool/'claims'/tid
        if state.exists():
            status[tid]=read(state)['status']
            if status[tid]!='COMPLETE':raise RuntimeError(f'{tid} {status[tid]}')
        elif (pool/'invalid'/(tid+'.json')).exists():raise RuntimeError(f'{tid} invalid')
        elif (run/'STARTED.json').exists():status[tid]='running'
        else:status[tid]='queued'
    done=sum(read(p)['scenes'] for p in root.glob('part-*/INFERRED.json'))
    scored=sum(read(p)['scenes'] for p in root.glob('part-*/SCORED.json'))
    write(root/'progress.json',dict(time=time.time(),queue=status,inferred=done,scored=scored,total=12146))
    print(time.strftime('%FT%TZ',time.gmtime()),done,scored,flush=True)
    if len(status)==26 and set(status.values())=={'COMPLETE'}:
        subprocess.run([sys.executable,'-B',TASK/'code/full_analysis.py'],check=True)
        break
    time.sleep(60)
