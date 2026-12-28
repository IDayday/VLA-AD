"""Maintain the native CPU dispatcher and native --watch publisher to event 303.

Source synchronization shares the native transaction lock. All job selection,
training budgets and result export remain in the supplied R38 implementation.
"""
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

from queue38 import root,jobs,done

HERE=Path(__file__).resolve().parent
SCOPE=Path('research/recogdrive-pareto/noisemap38-exploration')
SOURCES=('resource38.py','node38.sh','node38.py','control38.py','queue38.py',
         'publish.sh','train38.py','eval38.py','comfort38.py','cache38.py','freeze38.py',
         'guide38.py','loss38.py','export38.py','calibrate38.py','run.sh','dispatch38.py')


def alive(pid):
    try:
        return (Path('/proc')/str(pid)/'stat').read_text().split(') ',1)[1].split()[0]!='Z'
    except OSError:
        return False


def sync_source():
    repo=Path(os.environ['PUBLISH38'])
    with (root()/'private/publish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        subprocess.run(['git','fetch','origin','research/recogdrive-experiments'],cwd=repo,check=True)
        subprocess.run(['git','rebase','FETCH_HEAD'],cwd=repo,check=True)
        paths=[]
        for name in SOURCES:
            target=repo/SCOPE/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(HERE/name,target)
            paths.append(str(SCOPE/name))
        subprocess.run(['git','add','--',*paths],cwd=repo,check=True)
        changed=subprocess.run(['git','diff','--cached','--quiet','--',*paths],cwd=repo)
        if changed.returncode:
            subprocess.run(['git','commit','--only','-m','R38: isolate persistent parallel execution and publication','--',*paths],cwd=repo,check=True)
        for attempt in range(5):
            result=subprocess.run(['git','push','origin','HEAD:refs/heads/research/recogdrive-experiments'],cwd=repo)
            if result.returncode==0:
                return
            subprocess.run(['git','fetch','origin','research/recogdrive-experiments'],cwd=repo,check=True)
            subprocess.run(['git','rebase','FETCH_HEAD'],cwd=repo,check=True)
        raise RuntimeError('source publication remains pending')


def launch(kind):
    if kind=='publisher':
        cmd=['bash','publish.sh','--watch']
    else:
        cmd=['nice','-n','15','python','-Bu','dispatch38.py','--cpu','3']
    with (root()/'logs'/(kind+'.log')).open('ab') as log:
        proc=subprocess.Popen(cmd,cwd=HERE,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    (root()/'private'/(kind+'.pid')).write_text(str(proc.pid)+'\n')
    return proc


def main():
    with (root()/'private/control.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source_requested=root()/'private/SYNC_SOURCE'
        source_requested.touch()
        children={}
        retry_at={}
        while True:
            try:
                now=time.monotonic()
                if source_requested.exists():
                    sync_source()
                    source_requested.unlink()
                all_jobs=list(jobs())
                complete=all(done(j.name) for j in all_jobs)
                cpu_done=all(done(j.name) for j in all_jobs if j.role=='cpu')
                for kind,proc in list(children.items()):
                    rc=proc.poll()
                    if rc is None:
                        continue
                    del children[kind]
                    retry_at[kind]=now+(60 if rc else 10)
                    print(kind,'exit',rc,flush=True)
                    if kind=='publisher' and rc==0 and complete:
                        print('all 303 events published',flush=True)
                        return
                for kind in ('cpu','publisher'):
                    if kind=='cpu' and cpu_done:
                        continue
                    pidfile=root()/'private'/(kind+'.pid')
                    if kind in children or (pidfile.exists() and alive(int(pidfile.read_text()))):
                        continue
                    if now<retry_at.get(kind,0) or (root()/'YIELD').exists():
                        continue
                    children[kind]=launch(kind)
                    print('started',kind,flush=True)
            except Exception as error:
                print('control',type(error).__name__,str(error),flush=True)
            time.sleep(15)


if __name__=='__main__':
    os.umask(0o077)
    main()
