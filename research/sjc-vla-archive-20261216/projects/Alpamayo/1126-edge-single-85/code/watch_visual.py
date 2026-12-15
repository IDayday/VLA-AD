"""Track extraction and fitting, archive the result and independently confirm promising TUNE scores."""
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import sys
import time
from checkpoint import TASK,read,save
from round2_pair import compare
POOL=TASK.parents[1]/'compute-pool/pools/main'
REC=TASK/'records/f003-vision'
NAME='v010-original-visual'
PARENT='v009-original-large'
def run(file,*args):
    subprocess.run([sys.executable,'-B',TASK/'code'/file,*args],check=True)
def until(phase,paths,queue,live="f003-live.json"):
    while not all(f.exists() for f in paths):
        states={}
        for job in queue:
            p=POOL/'results'/job.name;s=POOL/'claims'/job.stem/'STARTED.json'
            state=read(p)['status'] if p.exists() else 'running' if s.exists() else 'waiting'
            if (POOL/'invalid'/job.name).exists():state='INVALID'
            if state not in ('waiting','running','COMPLETE'):raise RuntimeError(f'{job.stem}: {state}')
            states[job.stem]=state
        save(TASK/'work'/live,dict(stage=phase,time=datetime.now(timezone.utc).isoformat(),jobs=states))
        time.sleep(30)
def main():
    until('training and feature extraction',[TASK/'work/f003-fit/ACCEPTED.json',TASK/'work/f003-vision/development-projected/ACCEPTED.json'],list(REC.glob('edge85*.json')))
    run('visual_archive.py');run('index.py');run('audit_archives.py')
    out=TASK/'records'/NAME
    for phase in ('dev2048','confirm3072'):
        run('submit_visual.py',NAME,phase)
        folders=[TASK/'records'/v/phase for v in ('v008-original-residual',PARENT,NAME)]
        until(phase,[d/f'v{i}.json' for d in folders for i in (1,2)],[f for d in folders for f in d.glob('edge85*.json')])
        parent=compare(NAME,phase,PARENT)
        anchor=compare(NAME,phase,'v008-original-residual','VS_V008.json')
        if min(row['delta'] for row in parent.values())<=0:
            save(out/'selection.json',dict(status='held',stage=phase,reason='No improvement over v009 in both means.',parent=parent,anchor=anchor));return
    passes=all(q['delta']>=1.5 for stage in ('dev2048','confirm3072') for q in read(out/stage/'VS_V008.json')['results'].values())
    save(out/'selection.json',dict(status='eligible' if passes else 'held',rule='Gain versus v009 in both protocols in both groups, and >=1.5 versus v008 in all four comparisons.'))
if __name__=='__main__':
    try:main()
    except Exception as e:
        save(TASK/'work/f003-error.json',dict(error=repr(e),time=datetime.now(timezone.utc).isoformat()));raise
