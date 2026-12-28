"""Single CPU publisher for the fixed R36-0 completion events and counters."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

from panel36 import root,CHECKPOINTS,PARTS,SHARDS

HERE=Path(__file__).resolve().parent
SCOPE='research/recogdrive-pareto/noisemap36-boundary'
SOURCES=('node36.sh','supervise36.py','service36.py','runner36.py','physical36.py',
         'replay36.py','export36.py','queue36.py','panel36.py','run.sh','events36.py',
         'couple36.py','r36_boundary_pairs.py')
TASKS=['panel']+[kind+'-'+model+'-'+part+'-'+str(shard)
       for model in CHECKPOINTS for part in PARTS for shard in range(SHARDS)
       for kind in ('sample','export')]


def state():
    return tuple(name for name in TASKS if (root()/'public/jobs'/(name+'.json')).exists())


def publish():
    repo=Path(os.environ['PUBLISH36'])
    subprocess.run(['git','fetch','origin','research/recogdrive-experiments'],cwd=repo,check=True)
    subprocess.run(['git','rebase','FETCH_HEAD'],cwd=repo,check=True)
    target=repo/SCOPE
    target.mkdir(parents=True,exist_ok=True)
    for name in SOURCES:
        shutil.copyfile(HERE/name,target/name)
    subprocess.run(['git','add','--',SCOPE],cwd=repo,check=True)
    changed=subprocess.run(['git','diff','--cached','--quiet','--',SCOPE],cwd=repo)
    if changed.returncode:
        subprocess.run(['git','commit','--only','-m','R36: adapt isolated single-node execution and publication','--',SCOPE],cwd=repo,check=True)
    subprocess.run(['bash',str(HERE/'publish.sh')],cwd=HERE,check=True)


def main():
    with (root()/'private/service.lock').open('a') as lock,ThreadPoolExecutor(1) as pool:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=None
        publication=None
        target=None
        last=0
        while True:
            try:
                now=time.monotonic()
                done=state()
                if publication is not None and publication.done():
                    try:
                        publication.result()
                        previous=target
                        last=now
                    except Exception as error:
                        print('publication',type(error).__name__,flush=True)
                    publication=None
                if publication is None and (done!=previous or now-last>=600):
                    target=done
                    publication=pool.submit(publish)
                if len(done)==len(TASKS) and done==previous and publication is None:
                    return
            except Exception as error:
                print('publisher',type(error).__name__,flush=True)
            time.sleep(15)


if __name__=='__main__':
    os.umask(0o077)
    main()
