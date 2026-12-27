"""One CPU publication service for the isolated R34 run.

Cloud allocations execute allocation34.sh independently of this process. Only
this publication checkout receives source updates, fetches, rebases and pushes.
Scheduling and publication never read scores to choose work.
"""
from concurrent.futures import ThreadPoolExecutor
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from cloud34 import poll,records
from engine34 import root,put

HERE=Path(__file__).resolve().parent
SCOPE='research/recogdrive-pareto/noisemap34-retention'
SOURCES=('allocation34.sh','cloud34.py','node34.py','queue34.py','service34.py',
         'reference34.py','run.sh','scheduling34.py','EXECUTION.md')


def read(path,default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def snapshot():
    done=sorted(p.stem for p in (root()/'private/tasks').glob('*.done'))
    stages={}
    for arm in ('G1','G2'):
        value=read(root()/f'private/seed901931/training/{arm}/progress.json',{})
        stages[arm]={k:value[k] for k in ('epoch','step','training_scores','optimizer_steps') if k in value}
        if not value:
            stages[arm]=dict(step=0,status='waiting_reference_and_allocation')
    resources={slot:{k:entry[k] for k in ('status','devices','cpus','train_slots','inference_devices')}
               for slot,entry in records().items()}
    reference={folder.name:len(list(folder.glob('*.npz')))
              for folder in (root()/'private/reference/v1-8').glob('p*') if folder.is_dir()}
    state=dict(seed=901931,resources=resources,training=stages,
               completed=done,reference_completed_chunks=reference,
               reference_shards=8,training_epochs=20,training_steps_per_arm=26600,
               feedback_per_arm=27238400,
               scheduling=read(root()/'public/status/scheduling.json',{}),
               isolation='separate run, publication and private outputs; resource handoff follows the latest user authorization')
    put(root()/'public/status/controller.json',state)
    return state


def signature(state):
    return (tuple(state['completed']),state['scheduling'].get('handoff'),state['scheduling'].get('local',{}).get('kind'),
            tuple((k,v['status']) for k,v in state['resources'].items()),
            tuple((arm,min(int(v.get('step',0)),200)//200 if v.get('step',0)<200 else
                   1+int(v['step'])//1330) for arm,v in state['training'].items()),
            tuple(sorted(state['reference_completed_chunks'].items())))


def publish():
    repo=Path(os.environ['PUBLISH34'])
    # Refresh the publication-only checkout before reading the G0 public alias.
    subprocess.run(['git','fetch','origin','research/recogdrive-experiments'],cwd=repo,check=True)
    subprocess.run(['git','rebase','FETCH_HEAD'],cwd=repo,check=True)
    target=repo/SCOPE
    target.mkdir(parents=True,exist_ok=True)
    for name in SOURCES:
        shutil.copyfile(HERE/name,target/name)
    subprocess.run(['git','add','--',SCOPE],cwd=repo,check=True)
    changed=subprocess.run(['git','diff','--cached','--quiet','--',SCOPE],cwd=repo)
    if changed.returncode:
        subprocess.run(['git','commit','--only','-m','R34: isolate allocation, retries and incremental publication','--',SCOPE],cwd=repo,check=True)
    env=dict(os.environ,R34_PUBLIC_PARENT=str(repo/'research/recogdrive-pareto'))
    subprocess.run(['bash',str(HERE/'publish.sh')],cwd=HERE,env=env,check=True)


def main():
    private=root()/'private'
    private.mkdir(parents=True,exist_ok=True)
    with (private/'service.lock').open('a') as lock,ThreadPoolExecutor(1) as executor:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=None
        publication=None
        target=None
        last_publish=0
        last_poll=0
        while True:
            try:
                now=time.monotonic()
                if now-last_poll>=60:
                    try:
                        poll()
                    except Exception as error:
                        print('cloud_status',type(error).__name__,flush=True)
                    last_poll=now
                state=snapshot()
                observed=signature(state)
                if publication is not None and publication.done():
                    try:
                        publication.result()
                        previous=target
                        last_publish=now
                    except Exception as error:
                        print('publication',type(error).__name__,flush=True)
                    publication=None
                if publication is None and (observed!=previous or now-last_publish>=600):
                    target=observed
                    publication=executor.submit(publish)
            except Exception as error:
                print('controller',type(error).__name__,flush=True)
            time.sleep(20)


if __name__=='__main__':
    os.umask(0o077)
    main()
