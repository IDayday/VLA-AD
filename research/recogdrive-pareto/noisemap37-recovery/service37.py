"""One CPU publisher and CPU-queue recovery loop for the fixed 36 R37 jobs."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

from recover37 import root

HERE=Path(__file__).resolve().parent
SCOPE='research/recogdrive-pareto/noisemap37-recovery'
SOURCES=('node37.sh','supervise37.py','service37.py','recover37.py','feedback37.py',
         'census37.py','export37.py','credit37.py','queue37.py','run.sh')
TASKS=[kind+'-'+model+'-'+part+'-'+str(shard)
       for kind in ('census','sample','export') for model in ('A10','A20','D0')
       for part in ('cal','rep') for shard in (0,1)]


def state():
    return tuple(name for name in TASKS if (root()/'public/jobs'/(name+'.json')).exists())


def alive(pid):
    try:
        return (Path('/proc')/str(pid)/'stat').read_text().split(') ',1)[1].split()[0]!='Z'
    except OSError:
        return False


def cpu_queue(done):
    if sum(x.startswith('census-') for x in done)==12:
        return
    p=root()/'private/cpu.pid'
    if p.exists() and alive(int(p.read_text())):
        return
    with (root()/'logs/cpu.log').open('ab') as log:
        proc=subprocess.Popen(['nice','-n','15','bash','run.sh','cpu'],cwd=HERE,
            stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    p.write_text(str(proc.pid)+'\n')


def publish():
    repo=Path(os.environ['PUBLISH37'])
    subprocess.run(['git','fetch','origin','research/recogdrive-experiments'],cwd=repo,check=True)
    subprocess.run(['git','rebase','FETCH_HEAD'],cwd=repo,check=True)
    target=repo/SCOPE
    target.mkdir(parents=True,exist_ok=True)
    for name in SOURCES:
        shutil.copyfile(HERE/name,target/name)
    subprocess.run(['git','add','--',SCOPE],cwd=repo,check=True)
    changed=subprocess.run(['git','diff','--cached','--quiet','--',SCOPE],cwd=repo)
    if changed.returncode:
        subprocess.run(['git','commit','--only','-m','R37: adapt read-only reuse and parallel persistent execution','--',SCOPE],cwd=repo,check=True)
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
                cpu_queue(done)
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
